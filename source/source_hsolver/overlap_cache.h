#ifndef ABACUS_HSOLVER_OVERLAP_CACHE_H
#define ABACUS_HSOLVER_OVERLAP_CACHE_H

#include <array>
#include <cstddef>
#include <vector>

namespace hsolver
{
// 仅由固定离子步的 KS 求解器持有。每个进程仅保存分给自己的 k 点，
// 不保存 H、波函数或自旋密度。原件不能传给会改写 S 的本征求解器。
template <typename T>
class OverlapCache
{
  public:
    enum Mode { disabled, fill, reuse };

    static bool supported(std::size_t count)
    {
        return count == 2 || count == 4 || count == 8;
    }

    void clear()
    {
        complete_ = false;
        matrices_.clear();
        points_.clear();
    }

    template <typename Coordinates>
    Mode prepare(const Coordinates& k, const std::vector<int>& spin, int nks, int nspin,
                 int order, const int* desc, const std::vector<int>& ranks)
    {
        if (!supported(ranks.size()) || (nspin != 1 && nspin != 2) || nks <= 0 || nks % nspin
            || k.size() < nks || spin.size() < nks || order <= 0)
        {
            clear();
            return disabled;
        }
        const int count = nks / nspin;
        // 更大的基组或稠密 k 网格仍按原路径逐次收集，限制每进程额外内存。
        const std::size_t limit = (std::size_t(1) << 30) / sizeof(T);
        const std::size_t max_local = 1 + (count - 1) / ranks.size();
        if (std::size_t(order) * order > limit / max_local)
        {
            clear();
            return disabled;
        }
        std::vector<std::array<double, 3>> points(count);
        for (int i = 0; i < nks; ++i)
        {
            const std::array<double, 3> point = {k[i].x, k[i].y, k[i].z};
            if (i < count) points[i] = point;
            if (spin[i] != i / count || points[i % count] != point)
            {
                clear();
                return disabled;
            }
        }
        std::vector<int> layout(desc, desc + 9);
        layout.insert(layout.end(), ranks.begin(), ranks.end());
        layout.push_back(order);
        layout.push_back(nspin);
        if (points == points_ && layout == layout_ && complete_)
        {
            return reuse;
        }
        clear();
        points_.swap(points);
        layout_.swap(layout);
        matrices_.resize(count);
        return fill;
    }

    void save(int index, const std::vector<T>& work) { matrices_[index] = work; }
    const std::vector<T>& original(int index) const { return matrices_[index]; }
    void finish() { complete_ = true; }

  private:
    bool complete_ = false;
    std::vector<int> layout_;
    std::vector<std::array<double, 3>> points_;
    std::vector<std::vector<T>> matrices_;
};
} // namespace hsolver

#endif // ABACUS_HSOLVER_OVERLAP_CACHE_H
