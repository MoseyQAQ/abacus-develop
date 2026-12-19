#ifndef ABACUS_HSE_PHASE_PROBE_H
#define ABACUS_HSE_PHASE_PROBE_H

// 仅供独立的 probe 构建。每个进程单独写文件，无跨进程同步。
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include <stdexcept>
#include <cuda_runtime_api.h>

namespace HseProbe
{
inline double now()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline std::string prefix()
{
    const char* rank = std::getenv("OMPI_COMM_WORLD_RANK");
    if (!rank) throw std::runtime_error("Missing OpenMPI rank");
    return std::string("phase-") + rank;
}

inline FILE* log_file()
{
    static FILE* file = std::fopen((prefix()+".log").c_str(), "w");
    if (!file) throw std::runtime_error("Cannot open probe log");
    return file;
}

// 只在初始化各阶段边界采样。容器没有暴露作业 cgroup 时仍记录 RSS。
inline void memory(const std::string& name)
{
    const double time = now();
    unsigned long long current = 0;
    unsigned long long rss = 0;
    const char* path = std::getenv("HSE_PROBE_MEMORY");
    if (path)
    {
        if (FILE* file = std::fopen(path,"r"))
        {
            if (std::fscanf(file,"%llu",&current) != 1) current = 0;
            std::fclose(file);
        }
    }
    if (FILE* file = std::fopen("/proc/self/status","r"))
    {
        char line[256];
        while (std::fgets(line,sizeof(line),file))
            if (std::sscanf(line,"VmRSS: %llu",&rss) == 1) break;
        std::fclose(file);
    }
    static FILE* out = std::fopen((prefix()+"-memory.log").c_str(),"w");
    if (!out) throw std::runtime_error("Cannot open probe memory log");
    std::fprintf(out,"%s %.7f %llu %llu\n",name.c_str(),time,current,rss);
    std::fflush(out);
}

// 异步线程的时间区间用于与主线程对齐，不能相加得到墙钟。
inline void trace(const char* tag, int peer, double start, std::size_t bytes)
{
    const double stop = now();
    std::fprintf(log_file(),"span %s %d %.7f %.7f %zu\n",tag,peer,start,stop,bytes);
}

struct Record
{
    double seconds = 0;
    double device = 0;
    unsigned count = 0;
};

struct State
{
    std::map<std::string,Record> rows;
    const char* active = nullptr;
    double previous = 0;
    int step = 0;

    void select(const char* name)
    {
        const double t = now();
        if (active) rows[active].seconds += t-previous;
        previous = t;
        active = name;
    }
};

inline State& state()
{
    static thread_local State value;
    return value;
}

class Scope
{
    const char* parent;
  public:
    explicit Scope(const char* name) : parent(state().active)
    {
        if (std::strcmp(name,"sync")==0 && parent)
        {
            if (std::strcmp(parent,"diag1")==0) name = "sync.diag1";
            if (std::strcmp(parent,"diag2")==0) name = "sync.diag2";
            if (std::strcmp(parent,"cross1")==0) name = "sync.cross1";
            if (std::strcmp(parent,"cross2")==0) name = "sync.cross2";
        }
        next(name);
    }
    void next(const char* name)
    {
        state().select(name);
        ++state().rows[name].count;
    }
    ~Scope() { state().select(parent); }
};

class Window
{
    const char* tag;
    double start;
  public:
    explicit Window(const char* name) : tag(name), start(now())
    {
        if (state().active) throw std::runtime_error("Nested probe windows");
        state().rows.clear();
        state().select(tag);
    }
    ~Window()
    {
        State& s = state();
        s.select(nullptr);
        const double end = s.previous;
        FILE* log = log_file();
        std::fprintf(log,"window %s %d %.7f %.7f\n",tag,s.step,start,end);
        for (const std::pair<const std::string,Record>& row : s.rows)
        {
            std::fprintf(log,"row %s %.7f %.7f %u\n",row.first.c_str(),row.second.seconds,
                         row.second.device,row.second.count);
        }
        std::fflush(log);
    }
};

// 事件只在已有同步点读出，设备时间与主机时间单列。
class Events
{
    cudaEvent_t first;
    cudaEvent_t last;
    cudaStream_t stream;
    static void check(cudaError_t status)
    {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
  public:
    explicit Events(void* queue) : stream(static_cast<cudaStream_t>(queue))
    {
        check(cudaEventCreate(&first));
        check(cudaEventCreate(&last));
        check(cudaEventRecord(first,stream));
    }
    void stop() { check(cudaEventRecord(last,stream)); }
    void collect(const char* name)
    {
        float ms = 0;
        check(cudaEventElapsedTime(&ms,first,last));
        state().rows[name].device += ms * 0.001;
    }
    ~Events()
    {
        cudaEventDestroy(first);
        cudaEventDestroy(last);
    }
};

// 可选的 BTO-135 诊断。矩阵按 (a,b,R) 与 (b,a,-R) 配对。
inline bool symmetry()
{
    const char* flag = std::getenv("HSE_PROBE_SYMMETRY");
    return flag && std::strcmp(flag,"1")==0;
}

struct Difference
{
    std::size_t blocks = 0, elements = 0, missing = 0, bad_shape = 0, nonfinite = 0, unequal = 0;
    double maximum = 0, scale = 0;
    int worst[5]{};

    template<class A, class B, class Key>
    void add(const A& a, const B& b, int i, const Key& key)
    {
        const double error = std::abs(a-b);
        ++elements;
        if (!std::isfinite(error)) { ++nonfinite; return; }
        if (error != 0) ++unequal;
        scale = std::max(scale, double(std::max(std::abs(a),std::abs(b))));
        if (error > maximum)
        {
            maximum = error;
            worst[0] = i;
            worst[1] = key.first;
            for (int d=0; d<3; ++d) worst[d+2] = key.second[d];
        }
    }

    void print(const std::string& label) const
    {
        static FILE* out = std::fopen((prefix()+"-symmetry.log").c_str(),"w");
        if (!out) throw std::runtime_error("Cannot open symmetry log");
        std::fprintf(out,"%s %d blocks=%zu elements=%zu missing=%zu bad_shape=%zu nonfinite=%zu unequal=%zu "
                         "max=%.12g scale=%.12g relative=%.12g worst=%d,%d,%d,%d,%d\n",
                     label.c_str(),state().step,blocks,elements,missing,bad_shape,nonfinite,unequal,
                     maximum,scale,scale ? maximum/scale : 0,worst[0],worst[1],worst[2],worst[3],worst[4]);
        std::fflush(out);
    }
};

template<class Blocks, class Period>
void adjoint(const char* name, const Blocks& x, const Blocks& y, const Period& period)
{
    Difference diff;
    for (int side = 0; side < 2; ++side)
    {
        const Blocks& left = side ? y : x;
        const Blocks& right = side ? x : y;
        for (const auto& row : left)
            for (const auto& block : row.second)
            {
                auto key = block.first;
                key.first = row.first;
                for (int d=0; d<3; ++d)
                {
                    const int r = (period[d] - key.second[d]) % period[d];
                    key.second[d] = r > (period[d]-1)/2 ? r-period[d] : r;
                }
                const auto other = right.find(block.first.first);
                if (other == right.end() || !other->second.count(key)) { ++diff.missing; continue; }
                if (side) continue;
                const auto& a = block.second;
                const auto& b = other->second.at(key);
                ++diff.blocks;
                if (a.shape.size()!=2 || b.shape.size()!=2 || a.shape[0]!=b.shape[1] || a.shape[1]!=b.shape[0])
                {
                    ++diff.bad_shape;
                    continue;
                }
                for (std::size_t i=0; i<a.shape[0]; ++i)
                    for (std::size_t j=0; j<a.shape[1]; ++j)
                        diff.add(a.read_ptr()[i*a.shape[1]+j],std::conj(b.read_ptr()[j*a.shape[0]+i]),row.first,block.first);
            }
    }
    diff.print(name);
}

// 仅在两个 crossed 调用内部捕获下载结果，不改变正式 H 的累加顺序。
template<class Blocks>
Blocks*& capture()
{
    static thread_local Blocks* target = nullptr;
    return target;
}

struct Timer
{
    double& total;
    double begin;
    explicit Timer(double& value) : total(value), begin(now()) {}
    ~Timer() { total += now()-begin; }
};

template<class Blocks>
struct GradientCheck
{
    std::array<Blocks,4> original;
    std::array<Difference,4> differences;
    double projection = 0, diagnostic = 0;

    template<class Key, class Mat>
    void check(int pass, bool reverse, int i, const Key& k, const Mat& g)
    {
        Timer timer(diagnostic);
        auto& table = original[pass];
        if (!reverse) { table[i].emplace(k,g); return; }
        Difference& diff = differences[pass];
        if (!table.count(i) || !table.at(i).count(k)) { ++diff.missing; return; }
        auto& row = table.at(i);
        const Mat& a = row.at(k);
        ++diff.blocks;
        bool match = a.shape.size()==g.shape.size();
        for (std::size_t d=0; match && d<g.shape.size(); ++d) match = a.shape[d]==g.shape[d];
        if (match)
            for (std::size_t n=0; n<g.data->size(); ++n) diff.add(a.ptr()[n],g.ptr()[n],i,k);
        else ++diff.bad_shape;
        row.erase(k);
    }

    void finish()
    {
        for (int i=0; i<4; ++i)
        {
            for (const auto& row : original[i]) differences[i].missing += row.second.size();
            differences[i].print("dC"+std::to_string(i));
        }
    }
};

// 135 原子、3³ 网格。以实际输入键生成紧凑的块大小表，离线求交并集。
template<class Blocks>
void keys(const char* name,const Blocks& blocks)
{
    Scope sample("probe.keys");
    std::vector<std::uint16_t> sizes(135*135*27,0);
    std::size_t count = 0;
    std::size_t bytes = 0;
    for (const typename Blocks::value_type& row : blocks)
    {
        for (const typename Blocks::mapped_type::value_type& x : row.second)
        {
            std::size_t slot = row.first * 135 + x.first.first;
            for (const int c : x.first.second) slot = slot*3 + (c+3)%3;
            const std::size_t length = x.second.data->size() * sizeof(*x.second.ptr());
            if (length>65535 || !length || sizes.at(slot)) throw std::runtime_error("Invalid probe key");
            sizes[slot] = length;
            bytes += length;
            ++count;
        }
    }
    const std::string path = prefix()+"-"+std::to_string(state().step)+"-"+name+".bin";
    FILE* out = std::fopen(path.c_str(),"wb");
    if (!out) throw std::runtime_error("Cannot save block sizes");
    const std::size_t written = std::fwrite(sizes.data(),sizeof(std::uint16_t),sizes.size(),out);
    if (std::fclose(out) || written != sizes.size()) throw std::runtime_error("Short probe write");
    std::fprintf(log_file(),"keys %s %d %zu %zu\n",name,state().step,count,bytes);
}
}
#endif
