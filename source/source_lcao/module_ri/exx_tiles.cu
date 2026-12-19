#include "exx_tiles.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

namespace RI
{
namespace ExxTiles
{
namespace
{
template <Copy mode>
__global__ void copy_blocks(
    double *panel,
    int stride,
    int components,
    const Block *blocks)
{
    const Block block = blocks[blockIdx.x];
    const int width = block.cols * components;
    double *src = static_cast<double *>(block.data);
    double *dst = panel + (static_cast<size_t>(block.row) * stride + block.col) * components;
    for (int n = blockIdx.y * blockDim.x + threadIdx.x; n < block.rows * width; n += gridDim.y * blockDim.x)
    {
        const int row = n / width;
        const int col = n - row * width;
        const size_t idx = static_cast<size_t>(row) * stride * components + col;
        if (mode == Copy::gather)
        {
            dst[idx] = src[n];
        }
        else if (mode == Copy::scatter)
        {
            src[n] = dst[idx];
        }
        else
        {
            // 不同晶胞的贡献可能落到同一个周期像上。
            atomicAdd(src + n, dst[idx]);
        }
    }
}
} // namespace

std::size_t available_memory()
{
    std::size_t available = 0;
    std::size_t total = 0;
    const cudaError_t status = cudaMemGetInfo(&available, &total);
    if (status != cudaSuccess)
    {
        throw std::runtime_error(cudaGetErrorString(status));
    }
    return available;
}

// 默认池中已保留但当前未使用的页可供 DDLA 工作区复用。
std::size_t workspace_memory()
{
    const std::size_t free = available_memory();
#if CUDART_VERSION >= 11020
    int device = 0;
    cudaMemPool_t active = nullptr;
    cudaMemPool_t standard = nullptr;
    std::uint64_t reserved = 0;
    std::uint64_t used = 0;
    if (cudaGetDevice(&device) == cudaSuccess &&
        cudaDeviceGetMemPool(&active, device) == cudaSuccess &&
        cudaDeviceGetDefaultMemPool(&standard, device) == cudaSuccess && active == standard &&
        cudaMemPoolGetAttribute(active, cudaMemPoolAttrReservedMemCurrent, &reserved) == cudaSuccess &&
        cudaMemPoolGetAttribute(active, cudaMemPoolAttrUsedMemCurrent, &used) == cudaSuccess && reserved > used)
    {
        return free + reserved - used;
    }
#endif
    return free;
}

void trim_pool(std::size_t retain_bytes)
{
#if CUDART_VERSION >= 11020
    int device = 0;
    cudaMemPool_t active = nullptr;
    cudaMemPool_t standard = nullptr;
    if (cudaGetDevice(&device) == cudaSuccess &&
        cudaDeviceGetMemPool(&active, device) == cudaSuccess &&
        cudaDeviceGetDefaultMemPool(&standard, device) == cudaSuccess && active == standard)
    {
        const cudaError_t status = cudaMemPoolTrimTo(active, retain_bytes);
        if (status != cudaSuccess)
        {
            throw std::runtime_error(cudaGetErrorString(status));
        }
    }
#endif
}

void transfer(
    void *stream,
    Copy mode,
    void *panel,
    int stride,
    int components,
    const Block *blocks,
    int count)
{
    if (count == 0)
    {
        return;
    }
    cudaStream_t queue = static_cast<cudaStream_t>(stream);
    double *data = static_cast<double *>(panel);
    // 积分块数量少、块内元素多，让多个线程块共同搬运一个积分块。
    const dim3 grid(count, count < 32 ? 128 : (count < 512 ? 16 : 1));
    switch (mode)
    {
    case Copy::gather:
        copy_blocks<Copy::gather><<<grid, 256, 0, queue>>>(data, stride, components, blocks);
        break;
    case Copy::scatter:
        copy_blocks<Copy::scatter><<<grid, 256, 0, queue>>>(data, stride, components, blocks);
        break;
    case Copy::add:
        copy_blocks<Copy::add><<<grid, 256, 0, queue>>>(data, stride, components, blocks);
        break;
    }
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
    {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}
} // namespace ExxTiles
} // namespace RI
