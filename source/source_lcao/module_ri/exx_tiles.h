#ifndef ABACUS_EXX_TILES_H
#define ABACUS_EXX_TILES_H

#include <cstddef>

namespace RI
{
namespace ExxTiles
{
// 可选的常驻输出缓冲仅在显存有余量时启用。
std::size_t available_memory();
std::size_t workspace_memory();
void trim_pool(std::size_t retain_bytes);

// 行列以原矩阵元素为单位。密度矩阵和积分块的指针均指向 GPU。
struct Block
{
    void *data;
    int row;
    int col;
    int rows;
    int cols;
};

enum class Copy
{
    gather,
    scatter,
    add
};

// 每个复数的两个分量分别搬运和累加，不作共轭或精度转换。
void transfer(
    void *stream,
    Copy mode,
    void *panel,
    int stride,
    int components,
    const Block *blocks,
    int count);
} // namespace ExxTiles
} // namespace RI
#endif
