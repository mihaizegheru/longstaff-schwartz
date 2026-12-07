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
#include <linux/slab.h>
#include <linux/uaccess.h>

#define LSM_CMA_MAGIC 'L'
struct lsm_cma_alloc_info {
    __u64 size;
    __u64 phys_addr;
};
#define LSM_CMA_ALLOC _IOWR(LSM_CMA_MAGIC, 1, struct lsm_cma_alloc_info)

struct lsm_cma_ctx {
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

    if (cmd != LSM_CMA_ALLOC) {
        return -ENOTTY;
    }

    if (copy_from_user(&info, (void __user*)arg, sizeof(info))) {
        return -EFAULT;
    }

    if (info.size == 0 || ctx->virt_addr != NULL) {
        return -EINVAL;
    }

    ctx->size = PAGE_ALIGN((size_t)info.size);
    ctx->virt_addr =
        dma_alloc_coherent(lsm_cma_miscdev.this_device, ctx->size, &ctx->dma_handle, GFP_KERNEL);
    if (!ctx->virt_addr) {
        ctx->size = 0;
        return -ENOMEM;
    }

    info.size = ctx->size;
    info.phys_addr = (u64)ctx->dma_handle;

    if (copy_to_user((void __user*)arg, &info, sizeof(info))) {
        dma_free_coherent(lsm_cma_miscdev.this_device, ctx->size, ctx->virt_addr, ctx->dma_handle);
        ctx->virt_addr = NULL;
        ctx->size = 0;
        return -EFAULT;
    }

    return 0;
}

static int lsm_cma_mmap(struct file* filp, struct vm_area_struct* vma) {
    struct lsm_cma_ctx* ctx = filp->private_data;
    if (!ctx || !ctx->virt_addr) {
        return -EINVAL;
    }
    if ((vma->vm_end - vma->vm_start) > ctx->size) {
        return -EINVAL;
    }
    return dma_mmap_coherent(lsm_cma_miscdev.this_device, vma, ctx->virt_addr, ctx->dma_handle,
                             ctx->size);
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
    .mode = 0666,
};

static int __init lsm_cma_init(void) {
    int ret = misc_register(&lsm_cma_miscdev);
    if (ret) {
        return ret;
    }
    dma_coerce_mask_and_coherent(lsm_cma_miscdev.this_device, DMA_BIT_MASK(32));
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
