#include "tu_cs.h"
#include "tu_device.h"
#include "tu_queue.h"
#include "tu_wddm.h"

#include "util/os_time.h"
#include "vk_sync_timeline.h"

#include <memory>
#include <new>

struct wddm_bo {
   tu_bo base;
   tu_wddm_bo storage;
   list_head link;
   bool writable;
};

struct tu_wddm_backend {
   tu_wddm_device *device;
   list_head bos;
   unsigned bo_count;
};

struct wddm_sync : vk_sync {
   HANDLE event;
};

static VkResult
sync_init(vk_device *, vk_sync *sync, uint64_t value)
{
   auto *s = static_cast<wddm_sync *>(sync);
   s->event = CreateEventW(nullptr, TRUE, value != 0, nullptr);
   return s->event ? VK_SUCCESS : VK_ERROR_OUT_OF_HOST_MEMORY;
}

static void
sync_finish(vk_device *, vk_sync *sync)
{
   CloseHandle(static_cast<wddm_sync *>(sync)->event);
}

static VkResult
sync_signal(vk_device *device, vk_sync *sync, uint64_t)
{
   return SetEvent(static_cast<wddm_sync *>(sync)->event) ? VK_SUCCESS :
      vk_device_set_lost(device, "WDDM completion event signal failed");
}

static VkResult
sync_reset(vk_device *device, vk_sync *sync)
{
   return ResetEvent(static_cast<wddm_sync *>(sync)->event) ? VK_SUCCESS :
      vk_device_set_lost(device, "WDDM completion event reset failed");
}

static VkResult
sync_wait(vk_device *device, vk_sync *sync, uint64_t, vk_sync_wait_flags, uint64_t deadline)
{
   HANDLE event = static_cast<wddm_sync *>(sync)->event;
   for (;;) {
      if (vk_device_is_lost(device))
         return VK_ERROR_DEVICE_LOST;
      uint64_t now = os_time_get_nano();
      uint64_t ns = deadline > now ? deadline - now : 0;
      DWORD ms = DIV_ROUND_UP(MIN2(ns, UINT64_C(1000000000)), UINT64_C(1000000));
      DWORD result = WaitForSingleObject(event, ms);
      if (result == WAIT_OBJECT_0)
         return VK_SUCCESS;
      if (result != WAIT_TIMEOUT)
         return vk_device_set_lost(device, "WDDM completion event wait failed");
      if (ms == 1000 && vk_device_check_status(device) != VK_SUCCESS)
         return VK_ERROR_DEVICE_LOST;
      if (uint64_t(os_time_get_nano()) >= deadline)
         return VK_TIMEOUT;
   }
}

static const vk_sync_type wddm_sync_type = {
   .size = sizeof(wddm_sync),
   .features = vk_sync_features(VK_SYNC_FEATURE_BINARY | VK_SYNC_FEATURE_GPU_WAIT |
                                VK_SYNC_FEATURE_GPU_MULTI_WAIT | VK_SYNC_FEATURE_CPU_WAIT |
                                VK_SYNC_FEATURE_CPU_RESET | VK_SYNC_FEATURE_CPU_SIGNAL |
                                VK_SYNC_FEATURE_WAIT_PENDING),
   .init = sync_init,
   .finish = sync_finish,
   .signal = sync_signal,
   .reset = sync_reset,
   .wait = sync_wait,
};

static VkResult
device_init(tu_device *dev)
{
   auto *backend = new (std::nothrow) tu_wddm_backend{};
   if (!backend)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   VkResult result = tu_wddm_device_create(dev->physical_device->wddm_luid, &backend->device);
   if (result != VK_SUCCESS) {
      delete backend;
      return result;
   }
   list_inithead(&backend->bos);
   dev->fd = -1;
   dev->wddm = backend;
   return VK_SUCCESS;
}

static void
device_finish(tu_device *dev)
{
   tu_wddm_device_destroy(dev->wddm->device);
   delete dev->wddm;
}

static VkResult
device_status(tu_device *dev)
{
   if (tu_wddm_device_check_status(dev->wddm->device) != VK_SUCCESS)
      return vk_device_set_lost(&dev->vk, "WDDM device lost");
   return VK_SUCCESS;
}

static VkResult
bo_init(tu_device *dev, vk_object_base *base, tu_bo **out, uint64_t size, uint64_t align,
        uint64_t client_iova, VkMemoryPropertyFlags, tu_bo_alloc_flags flags,
        tu_sparse_vma *lazy, const char *name)
{
   if (client_iova || (flags & TU_BO_ALLOC_REPLAYABLE))
      return VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS;
   if (flags & (TU_BO_ALLOC_SHAREABLE | TU_BO_ALLOC_DMABUF))
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;
   if (lazy)
      return VK_ERROR_FEATURE_NOT_PRESENT;
   std::unique_ptr<wddm_bo> bo(new (std::nothrow) wddm_bo{});
   if (!bo)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   VkResult result = tu_wddm_bo_create(dev->wddm->device, size, &bo->storage,
                                       flags & TU_BO_ALLOC_GPU_READ_ONLY);
   if (result != VK_SUCCESS)
      return result;
   bo->base.size = bo->storage.size;
   bo->base.iova = bo->storage.iova;
   if ((align && (bo->base.iova & (align - 1))) ||
       ((flags & TU_BO_ALLOC_NO_32B_ROLLOVER) && (bo->base.iova >> 32) != ((bo->base.iova + size - 1) >> 32))) {
      result = tu_wddm_bo_destroy(dev->wddm->device, &bo->storage);
      return result == VK_SUCCESS ? VK_ERROR_OUT_OF_DEVICE_MEMORY : result;
   }
   bo->base.gem_handle = bo->storage.handle;
   bo->base.map = bo->storage.map;
   bo->base.never_unmap = true;
   bo->base.refcnt = 1;
   bo->base.base = base;
   bo->base.name = tu_debug_bos_add(dev, size, name);
   bo->writable = !(flags & TU_BO_ALLOC_GPU_READ_ONLY);
   tu_dump_bo_init(dev, &bo->base);
   mtx_lock(&dev->bo_mutex);
   list_addtail(&bo->link, &dev->wddm->bos);
   ++dev->wddm->bo_count;
   mtx_unlock(&dev->bo_mutex);
   *out = &bo.release()->base;
   return VK_SUCCESS;
}

static void
bo_finish(tu_device *dev, tu_bo *base)
{
   auto *bo = container_of(base, wddm_bo, base);
   if (!p_atomic_dec_zero(&bo->base.refcnt))
      return;
   mtx_lock(&dev->bo_mutex);
   list_del(&bo->link);
   --dev->wddm->bo_count;
   mtx_unlock(&dev->bo_mutex);
   tu_dump_bo_del(dev, base);
   tu_debug_bos_del(dev, base);
   if (tu_wddm_bo_destroy(dev->wddm->device, &bo->storage) != VK_SUCCESS)
      vk_device_set_lost(&dev->vk, "WDDM buffer teardown failed");
   delete bo;
}

struct wddm_submit {
   util_dynarray entries;
   bool out_of_memory;
};

static void *
submit_create(tu_device *)
{
   return new (std::nothrow) wddm_submit{};
}

static void
submit_finish(tu_device *, void *data)
{
   auto *submit = static_cast<wddm_submit *>(data);
   util_dynarray_fini(&submit->entries);
   delete submit;
}

static void
submit_add_entries(tu_device *, void *data, tu_cs_entry *entries, unsigned count)
{
   auto *submit = static_cast<wddm_submit *>(data);
   if (!count || submit->out_of_memory)
      return;
   auto *dst = util_dynarray_grow(&submit->entries, tu_cs_entry, count);
   if (dst)
      memcpy(dst, entries, size_t(count) * sizeof(tu_cs_entry));
   else
      submit->out_of_memory = true;
}

static VkResult
execute_entries(tu_device *dev, wddm_submit *submit)
{
   unsigned count = util_dynarray_num_elements(&submit->entries, tu_cs_entry);
   if (!count)
      return VK_SUCCESS;
   unsigned bo_count = dev->wddm->bo_count;
   std::unique_ptr<tu_wddm_submit_bo[]> bos(new (std::nothrow) tu_wddm_submit_bo[bo_count]);
   if (!bos)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   unsigned i = 0;
   list_for_each_entry(wddm_bo, bo, &dev->wddm->bos, link) {
      bo->base.submit_bo_list_idx = i;
      bos[i++] = {&bo->storage, bo->writable};
   }

   auto *entries = static_cast<const tu_cs_entry *>(util_dynarray_begin(&submit->entries));
   tu_wddm_ib ibs[TU_WDDM_MAX_IBS];
   while (count) {
      unsigned n = MIN2(count, ARRAY_SIZE(ibs));
      for (unsigned j = 0; j < n; ++j)
         ibs[j] = {entries[j].bo->submit_bo_list_idx, entries[j].offset, entries[j].size};
      VkResult result = tu_wddm_submit_and_wait(dev->wddm->device, bos.get(), bo_count, ibs, n);
      if (result != VK_SUCCESS)
         return vk_device_set_lost(&dev->vk, "WDDM queue submission failed (%d)", result);
      count -= n;
      entries += n;
   }
   return VK_SUCCESS;
}

static VkResult
queue_submit(tu_queue *queue, void *data, struct vk_sync_wait *waits, uint32_t wait_count,
             struct vk_sync_signal *signals, uint32_t signal_count, tu_u_trace_submission_data *)
{
   auto *submit = static_cast<wddm_submit *>(data);
   tu_device *dev = queue->device;
   if (submit->out_of_memory)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   VkResult result = vk_sync_wait_many(&dev->vk, wait_count, waits, VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
   if (result != VK_SUCCESS)
      return result;
   mtx_lock(&dev->bo_mutex);
   result = execute_entries(dev, submit);
   mtx_unlock(&dev->bo_mutex);
   if (result == VK_SUCCESS)
      result = vk_sync_signal_many(&dev->vk, signal_count, signals);
   return result;
}

static const tu_knl wddm_knl = {
   .name = "wddm",
   .device_init = device_init,
   .device_finish = device_finish,
   .device_get_gpu_timestamp = [](tu_device *, uint64_t *) { return -1; },
   .device_get_suspend_count = [](tu_device *, uint64_t *) { return -1; },
   .device_check_status = device_status,
   .submitqueue_new = [](tu_device *dev, tu_queue *) { return int(tu_wddm_context_create(dev->wddm->device)); },
   .submitqueue_close = [](tu_device *, tu_queue *) {},
   .bo_init = bo_init,
   .bo_init_dmabuf = [](tu_device *, tu_bo **, uint64_t, uint64_t, tu_bo_alloc_flags, int) {
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;
   },
   .bo_export_dmabuf = [](tu_device *, tu_bo *) { return -1; },
   .bo_map = [](tu_device *, tu_bo *, void *) { return VK_ERROR_MEMORY_MAP_FAILED; },
   .bo_allow_dump = [](tu_device *, tu_bo *bo) { bo->dump = true; },
   .bo_finish = bo_finish,
   .submit_create = submit_create,
   .submit_finish = submit_finish,
   .submit_add_entries = submit_add_entries,
   .queue_submit = queue_submit,
   .queue_wait_fence = [](tu_queue *queue, uint32_t, uint64_t) {
      return device_status(queue->device);
   },
};

struct adapter_list {
   tu_instance *instance;
   list_head devices;
};

static VkResult
add_adapter(void *data, const tu_wddm_adapter *adapter)
{
   if (adapter->gpu_id != 660)
      return VK_SUCCESS;
   auto *pending = static_cast<adapter_list *>(data);
   auto *instance = pending->instance;
   auto *dev = static_cast<tu_physical_device *>(vk_zalloc(
      &instance->vk.alloc, sizeof(tu_physical_device), 8, VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE));
   if (!dev)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   dev->instance = instance;
   dev->local_fd = dev->master_fd = dev->kgsl_dma_fd = -1;
   dev->wddm_luid = adapter->luid;
   dev->dev_id.gpu_id = adapter->gpu_id;
   dev->dev_id.chip_id = adapter->chip_id;
   dev->gmem_base = adapter->gmem_base;
   dev->gmem_size = adapter->gmem_size;
   dev->uche_trap_base = UINT64_C(0x1fffffffff000);
   dev->va_start = adapter->minimum_address;
   dev->va_size = adapter->va_size;
   dev->heap.size = tu_get_system_heap_size(dev);
   dev->heap.flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
   dev->submitqueue_priority_count = 1;
   dev->ubwc_config.highest_bank_bit = adapter->highest_bank_bit;
   dev->ubwc_config.bank_swizzle_levels = ~0u;
   dev->ubwc_config.macrotile_mode = FDL_MACROTILE_INVALID;
   dev->sync_types[0] = &wddm_sync_type;
   dev->timeline_type = vk_sync_timeline_get_type(&wddm_sync_type);
   dev->sync_types[1] = &dev->timeline_type.sync;
   VkResult result = tu_physical_device_init(dev, instance);
   if (result != VK_SUCCESS) {
      vk_free(&instance->vk.alloc, dev);
      return result;
   }
   auto &ext = dev->vk.supported_extensions;
   ext.KHR_external_fence_fd = false;
   ext.KHR_external_memory_fd = false;
   ext.KHR_external_semaphore_fd = false;
   ext.EXT_external_memory_dma_buf = false;
   ext.EXT_image_drm_format_modifier = false;
   ext.EXT_physical_device_drm = false;
   ext.EXT_map_memory_placed = false;
   ext.KHR_calibrated_timestamps = false;
   ext.EXT_calibrated_timestamps = false;
   dev->vk.supported_features.memoryMapPlaced = false;
   dev->vk.supported_features.memoryUnmapReserve = false;
   auto &props = dev->vk.properties;
   memcpy(props.deviceLUID, &adapter->luid, VK_LUID_SIZE);
   props.deviceLUIDValid = true;
   props.deviceNodeMask = 1;
   props.maxMemoryAllocationSize = TU_WDDM_MAX_BO_SIZE;
   props.maxBufferSize = TU_WDDM_MAX_BO_SIZE;
   props.maxMemoryAllocationCount = adapter->max_bos;
   dev->emulate_second_queue = -1;
   list_addtail(&dev->vk.link, &pending->devices);
   return VK_SUCCESS;
}

VkResult
tu_knl_wddm_enumerate(tu_instance *instance)
{
   instance->knl = &wddm_knl;
   adapter_list pending = {instance};
   list_inithead(&pending.devices);
   VkResult result = tu_wddm_enumerate_adapters(&pending, add_adapter);
   if (result == VK_SUCCESS) {
      list_splicetail(&pending.devices, &instance->vk.physical_devices.list);
   } else {
      list_for_each_entry_safe(vk_physical_device, dev, &pending.devices, link) {
         list_del(&dev->link);
         instance->vk.physical_devices.destroy(dev);
      }
   }
   return result;
}
