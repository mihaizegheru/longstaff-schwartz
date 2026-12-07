// Minimal Linux character device (/dev/lsm_cma) allocating a physically
// contiguous, cache-coherent CMA buffer for PL AXI4-Master DMA on KR260.
//
// Usage from userspace:
//   1. open("/dev/lsm_cma", O_RDWR)
//   2. ioctl(fd, LSM_CMA_ALLOC, &info)  -> allocates info.size bytes, returns info.phys_addr
//   3. mmap(NULL, info.size, PROT_READ|PROT_WRITE, MAP_SHARED, fd, 0)
//   4. close(fd) automatically frees the CMA allocation.

#include <linux/dma-mapping.h>
#include <linux/fs.h>
#include <linux/ioctl.h>
#include <linux/miscdevice.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/slab.h>
#include <linux/uaccess.h>

#define LSM_CMA_MAGIC 'L'
#define LSM_CMA_MAX_SIZE (256UL * 1024UL * 1024UL)
struct lsm_cma_alloc_info {
    __u64 size;
    __u64 phys_addr;
};
#define LSM_CMA_ALLOC _IOWR(LSM_CMA_MAGIC, 1, struct lsm_cma_alloc_info)

struct lsm_cma_ctx {
    struct mutex lock;
    void* virt_addr;
    dma_addr_t dma_handle;
    size_t size;
};

static struct miscdevice lsm_cma_miscdev;

static int lsm_cma_open(struct inode* inode, struct file* filp) {
    struct lsm_cma_ctx* ctx = kzalloc(sizeof(*ctx), GFP_KERNEL);
    if (!ctx) {
        return -ENOMEM;
    }
    mutex_init(&ctx->lock);
    filp->private_data = ctx;
    return 0;
}

static int lsm_cma_release(struct inode* inode, struct file* filp) {
    struct lsm_cma_ctx* ctx = filp->private_data;
    if (ctx) {
        if (ctx->virt_addr) {
            dma_free_coherent(lsm_cma_miscdev.this_device, ctx->size, ctx->virt_addr,
                              ctx->dma_handle);
        }
        kfree(ctx);
    }
    return 0;
}

static long lsm_cma_ioctl(struct file* filp, unsigned int cmd, unsigned long arg) {
    struct lsm_cma_ctx* ctx = filp->private_data;
    struct lsm_cma_alloc_info info;
    size_t aligned_size;
    void* virt;
    dma_addr_t handle;

    if (cmd != LSM_CMA_ALLOC) {
        return -ENOTTY;
    }

    if (copy_from_user(&info, (void __user*)arg, sizeof(info))) {
        return -EFAULT;
    }

    if (info.size == 0 || info.size > LSM_CMA_MAX_SIZE) {
        return -EINVAL;
    }

    aligned_size = PAGE_ALIGN((size_t)info.size);

    mutex_lock(&ctx->lock);
    if (ctx->virt_addr != NULL) {
        mutex_unlock(&ctx->lock);
        return -EINVAL;
    }

    virt = dma_alloc_coherent(lsm_cma_miscdev.this_device, aligned_size, &handle, GFP_KERNEL);
    if (!virt) {
        mutex_unlock(&ctx->lock);
        return -ENOMEM;
    }

    info.size = aligned_size;
    info.phys_addr = (u64)handle;
    if (info.phys_addr >= 0x80000000ULL || aligned_size > 0x80000000ULL - info.phys_addr) {
        dma_free_coherent(lsm_cma_miscdev.this_device, aligned_size, virt, handle);
        mutex_unlock(&ctx->lock);
        return -ERANGE;
    }

    if (copy_to_user((void __user*)arg, &info, sizeof(info))) {
        dma_free_coherent(lsm_cma_miscdev.this_device, aligned_size, virt, handle);
        mutex_unlock(&ctx->lock);
        return -EFAULT;
    }

    ctx->virt_addr = virt;
    ctx->dma_handle = handle;
    ctx->size = aligned_size;
    mutex_unlock(&ctx->lock);
    return 0;
}

static int lsm_cma_mmap(struct file* filp, struct vm_area_struct* vma) {
    struct lsm_cma_ctx* ctx = filp->private_data;
    int ret;

    if (!ctx || vma->vm_pgoff != 0) {
        return -EINVAL;
    }

    mutex_lock(&ctx->lock);
    if (!ctx->virt_addr || (vma->vm_end - vma->vm_start) > ctx->size) {
        mutex_unlock(&ctx->lock);
        return -EINVAL;
    }
    ret = dma_mmap_coherent(lsm_cma_miscdev.this_device, vma, ctx->virt_addr, ctx->dma_handle,
                            ctx->size);
    mutex_unlock(&ctx->lock);
    return ret;
}

static const struct file_operations lsm_cma_fops = {
    .owner = THIS_MODULE,
    .open = lsm_cma_open,
    .release = lsm_cma_release,
    .unlocked_ioctl = lsm_cma_ioctl,
    .mmap = lsm_cma_mmap,
};

static struct miscdevice lsm_cma_miscdev = {
    .minor = MISC_DYNAMIC_MINOR,
    .name = "lsm_cma",
    .fops = &lsm_cma_fops,
    .mode = 0600,
};

static int __init lsm_cma_init(void) {
    int ret = misc_register(&lsm_cma_miscdev);
    if (ret) {
        return ret;
    }
    ret = dma_coerce_mask_and_coherent(lsm_cma_miscdev.this_device, DMA_BIT_MASK(32));
    if (ret) {
        pr_err("lsm_cma: dma_coerce_mask_and_coherent(32) failed: %d\n", ret);
        misc_deregister(&lsm_cma_miscdev);
        return ret;
    }
    pr_info("lsm_cma: registered /dev/lsm_cma\n");
    return 0;
}

static void __exit lsm_cma_exit(void) {
    misc_deregister(&lsm_cma_miscdev);
}

module_init(lsm_cma_init);
module_exit(lsm_cma_exit);

MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Coherent CMA buffer allocator for KR260 PL DMA");
