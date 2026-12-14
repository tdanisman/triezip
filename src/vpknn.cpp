// Metric-tree competitors for the ZM q-filter:
//   --dist lzjd : Lempel-Ziv Jaccard distance (Raff & Nicholas, KDD 2017) on the exact
//                 LZ78 phrase sets (64-bit phrase hashes), 1 - |A n B| / |A u B|. A true
//                 metric, so the VP-tree search is exact.
//   --dist ncd  : gzip-NCD as in Jiang et al. (2023). Not a metric: the same VP-tree search
//                 is only approximate (the setting of BK-/metric-tree NCD indexes).
// Both: brute force (--bf) and VP-tree search, neighbours ranked by (d, train index).
//
// Usage: vpknn train.bin query.bin k out_prefix --dist lzjd|ncd [--bf] [--vp] [--leaf L]
//              [--threads T] [--seed S]
// Writes out_prefix.<dist>_bf.txt / .<dist>_vp.txt ("%.17g %d" pairs) and key=value stats.
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <omp.h>
#include <zlib.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

using namespace std;

static double nowSec() { return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }

static vector<string> readDocs(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    uint32_t n;
    fread(&n, 4, 1, f);
    vector<string> d(n);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t L;
        fread(&L, 4, 1, f);
        d[i].resize(L);
        if (L) fread(&d[i][0], 1, L, f);
    }
    fclose(f);
    return d;
}

// ---------------------------------------------------------------- zlib (run-time loaded)
typedef int(ZEXPORT* pDeflateInit2)(z_streamp, int, int, int, int, int, const char*, int);
typedef int(ZEXPORT* pDeflate)(z_streamp, int);
typedef int(ZEXPORT* pDeflateEnd)(z_streamp);
typedef int(ZEXPORT* pDeflateReset)(z_streamp);
typedef uLong(ZEXPORT* pDeflateBound)(z_streamp, uLong);
static pDeflateInit2 zInit2;
static pDeflate zDeflate;
static pDeflateEnd zEnd;
static pDeflateReset zReset;
static pDeflateBound zBound;

static void loadZlib() {
#ifdef _WIN32
    char path[MAX_PATH];
    GetModuleFileNameA(NULL, path, MAX_PATH);
    string p(path);
    p = p.substr(0, p.find_last_of("\\/") + 1) + "zlib1.dll";
    HMODULE h = LoadLibraryA(p.c_str());
#define ZSYM(name) GetProcAddress(h, name)
#else
    string p = "libz.so.1";  // the system zlib
    void* h = dlopen(p.c_str(), RTLD_NOW);
#define ZSYM(name) dlsym(h, name)
#endif
    if (!h) { fprintf(stderr, "cannot load %s\n", p.c_str()); exit(1); }
    zInit2 = (pDeflateInit2)ZSYM("deflateInit2_");
    zDeflate = (pDeflate)ZSYM("deflate");
    zEnd = (pDeflateEnd)ZSYM("deflateEnd");
    zReset = (pDeflateReset)ZSYM("deflateReset");
    zBound = (pDeflateBound)ZSYM("deflateBound");
}

struct Gz {
    z_stream s;
    vector<unsigned char> out;
    Gz() {
        memset(&s, 0, sizeof(s));
        zInit2(&s, 9, Z_DEFLATED, 31, 8, Z_DEFAULT_STRATEGY, ZLIB_VERSION, (int)sizeof(z_stream));
        out.resize(1 << 16);
    }
    ~Gz() { zEnd(&s); }
    size_t len(const string& a, const string* b = nullptr) {
        zReset(&s);
        size_t na = a.size(), nb = b ? b->size() + 1 : 0;
        size_t need = zBound(&s, (uLong)(na + nb)) + 64;
        if (out.size() < need) out.resize(need);
        s.next_out = out.data();
        s.avail_out = (uInt)out.size();
        s.next_in = (Bytef*)a.data();
        s.avail_in = (uInt)na;
        int r;
        if (b) {
            r = zDeflate(&s, Z_NO_FLUSH);
            static const char sp = ' ';
            s.next_in = (Bytef*)&sp;
            s.avail_in = 1;
            r = zDeflate(&s, Z_NO_FLUSH);
            s.next_in = (Bytef*)b->data();
            s.avail_in = (uInt)b->size();
        }
        r = zDeflate(&s, Z_FINISH);
        if (r != Z_STREAM_END) { fprintf(stderr, "deflate error\n"); exit(1); }
        return s.total_out;
    }
};

// ---------------------------------------------------------------- distances
static vector<uint64_t> lzSet(const string& x) {
    // LZJD's LZ78 variant: grow the current phrase until it is new, add it, restart.
    unordered_set<uint64_t> s;
    s.reserve(x.size() / 2 + 8);
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : x) {
        h = (h ^ c) * 1099511628211ULL;
        h ^= h >> 29;
        if (s.insert(h).second) h = 1469598103934665603ULL;
    }
    vector<uint64_t> v(s.begin(), s.end());
    sort(v.begin(), v.end());
    return v;
}

struct Space {
    int mode = 0;  // 0 lzjd, 1 ncd
    // lzjd
    vector<vector<uint64_t>> sets;
    // ncd
    const vector<string>* docs = nullptr;
    vector<double> c;
    static double jacc(const vector<uint64_t>& a, const vector<uint64_t>& b) {
        if (a.empty() && b.empty()) return 0.0;
        size_t i = 0, j = 0, inter = 0;
        while (i < a.size() && j < b.size()) {
            if (a[i] < b[j]) i++;
            else if (a[i] > b[j]) j++;
            else { inter++; i++; j++; }
        }
        double uni = (double)(a.size() + b.size() - inter);
        return 1.0 - (double)inter / uni;
    }
};

// A point is either a training document (index >= 0) or the current query.
struct Query {
    const string* x = nullptr;
    vector<uint64_t> set;
    double cx = 0;
};

static inline double distQ(const Space& S, Gz& g, const Query& q, int y) {
    if (S.mode == 0) return Space::jacc(q.set, S.sets[y]);
    double cxy = (double)g.len(*q.x, &(*S.docs)[y]);
    return (cxy - min(q.cx, S.c[y])) / max(q.cx, S.c[y]);
}
static inline double distT(const Space& S, Gz& g, int a, int b) {
    if (S.mode == 0) return Space::jacc(S.sets[a], S.sets[b]);
    double cxy = (double)g.len((*S.docs)[a], &(*S.docs)[b]);
    return (cxy - min(S.c[a], S.c[b])) / max(S.c[a], S.c[b]);
}

// ---------------------------------------------------------------- top-k
struct Res { double d; int idx; };
static inline bool lessRes(const Res& a, const Res& b) { return a.d < b.d || (a.d == b.d && a.idx < b.idx); }
struct TopK {
    int k;
    vector<Res> v;
    explicit TopK(int k) : k(k) {}
    void offer(double d, int i) {
        Res r{d, i};
        if ((int)v.size() < k) v.insert(upper_bound(v.begin(), v.end(), r, lessRes), r);
        else if (lessRes(r, v.back())) { v.pop_back(); v.insert(upper_bound(v.begin(), v.end(), r, lessRes), r); }
    }
    bool full() const { return (int)v.size() == k; }
    double tau() const { return v.back().d; }
};

// ---------------------------------------------------------------- VP-tree
struct VNode {
    int vp = -1;
    int lo = 0, hi = 0;          // leaf bucket [lo, hi) in perm, if left < 0
    int left = -1, right = -1;   // children (inner: d <= mu, outer: d >= mu)
    double inLo = 0, inHi = 0, outLo = 0, outHi = 0;  // distance ranges from vp of each side
};

struct VPTree {
    vector<VNode> nodes;
    vector<int> perm;
    int leaf = 8;
    uint64_t buildEvals = 0;

    int build(const Space& S, int lo, int hi, mt19937_64& rng, vector<double>& dbuf, int depth) {
        int id = (int)nodes.size();
        nodes.push_back(VNode());
        if (hi - lo <= leaf) { nodes[id].lo = lo; nodes[id].hi = hi; return id; }
        int pick = lo + (int)(rng() % (uint64_t)(hi - lo));
        swap(perm[lo], perm[pick]);
        int vp = perm[lo];
        int m = hi - lo - 1;
        vector<pair<double, int>> dp(m);
        if (S.mode == 1 && m > 64) {
#pragma omp parallel
            {
                Gz g;
#pragma omp for schedule(static)
                for (int i = 0; i < m; i++) dp[i] = {distT(S, g, vp, perm[lo + 1 + i]), perm[lo + 1 + i]};
            }
        } else if (m > 4096) {
#pragma omp parallel
            {
                Gz* g = S.mode == 1 ? new Gz() : nullptr;
#pragma omp for schedule(static)
                for (int i = 0; i < m; i++) dp[i] = {S.mode == 0 ? Space::jacc(S.sets[vp], S.sets[perm[lo + 1 + i]]) : distT(S, *g, vp, perm[lo + 1 + i]), perm[lo + 1 + i]};
                delete g;
            }
        } else {
            Gz* g = S.mode == 1 ? new Gz() : nullptr;
            for (int i = 0; i < m; i++) dp[i] = {S.mode == 0 ? Space::jacc(S.sets[vp], S.sets[perm[lo + 1 + i]]) : distT(S, *g, vp, perm[lo + 1 + i]), perm[lo + 1 + i]};
            delete g;
        }
        buildEvals += m;
        int half = m / 2;
        nth_element(dp.begin(), dp.begin() + half, dp.end());
        double mu = dp[half].first;
        double inLo = 1e300, inHi = -1e300, outLo = 1e300, outHi = -1e300;
        for (int i = 0; i < m; i++) {
            perm[lo + 1 + i] = dp[i].second;
            if (i < half) { inLo = min(inLo, dp[i].first); inHi = max(inHi, dp[i].first); }
            else { outLo = min(outLo, dp[i].first); outHi = max(outHi, dp[i].first); }
        }
        (void)mu;
        nodes[id].vp = vp;
        nodes[id].inLo = inLo; nodes[id].inHi = inHi; nodes[id].outLo = outLo; nodes[id].outHi = outHi;
        int l = half > 0 ? build(S, lo + 1, lo + 1 + half, rng, dbuf, depth + 1) : -1;
        int r = build(S, lo + 1 + half, hi, rng, dbuf, depth + 1);
        nodes[id].left = l;
        nodes[id].right = r;
        return id;
    }

    void search(const Space& S, Gz& g, const Query& q, int id, TopK& top, uint64_t& evals) const {
        const VNode& nd = nodes[id];
        if (nd.vp < 0) {
            for (int i = nd.lo; i < nd.hi; i++) { top.offer(distQ(S, g, q, perm[i]), perm[i]); evals++; }
            return;
        }
        double dq = distQ(S, g, q, nd.vp);
        evals++;
        top.offer(dq, nd.vp);
        // lower bounds from the triangle inequality and each side's distance range
        double lbIn = nd.left >= 0 ? max(0.0, max(nd.inLo - dq, dq - nd.inHi)) : 1e300;
        double lbOut = max(0.0, max(nd.outLo - dq, dq - nd.outHi));
        const double eps = 1e-9;  // floating-point slack: never prune a possible tie
        int first = nd.right, second = nd.left;
        double lb1 = lbOut, lb2 = lbIn;
        if (lbIn <= lbOut) { first = nd.left; second = nd.right; lb1 = lbIn; lb2 = lbOut; }
        if (first >= 0 && (!top.full() || lb1 <= top.tau() + eps)) search(S, g, q, first, top, evals);
        if (second >= 0 && (!top.full() || lb2 <= top.tau() + eps)) search(S, g, q, second, top, evals);
    }
};

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: vpknn train.bin query.bin k out_prefix --dist lzjd|ncd [--bf] [--vp] [--leaf L] [--threads T] [--seed S]\n");
        return 1;
    }
    int k = atoi(argv[3]);
    string outp = argv[4], dist = "lzjd";
    bool doBF = false, doVP = false;
    int threads = omp_get_max_threads(), leaf = 8;
    uint64_t seed = 1;
    for (int i = 5; i < argc; i++) {
        if (!strcmp(argv[i], "--dist") && i + 1 < argc) dist = argv[++i];
        else if (!strcmp(argv[i], "--bf")) doBF = true;
        else if (!strcmp(argv[i], "--vp")) doVP = true;
        else if (!strcmp(argv[i], "--leaf") && i + 1 < argc) leaf = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
    }
    omp_set_num_threads(threads);
    loadZlib();
    vector<string> train = readDocs(argv[1]), query = readDocs(argv[2]);
    int n = (int)train.size(), m = (int)query.size();
    Space S;
    S.mode = dist == "ncd" ? 1 : 0;
    S.docs = &train;

    double t0 = nowSec();
    if (S.mode == 0) {
        S.sets.resize(n);
#pragma omp parallel for schedule(dynamic, 256)
        for (int i = 0; i < n; i++) S.sets[i] = lzSet(train[i]);
    } else {
        S.c.resize(n);
#pragma omp parallel
        {
            Gz g;
#pragma omp for schedule(dynamic, 256)
            for (int i = 0; i < n; i++) S.c[i] = (double)g.len(train[i]);
        }
    }
    double prepSec = nowSec() - t0;
    vector<Query> Q(m);
    for (int i = 0; i < m; i++) {
        Q[i].x = &query[i];
        if (S.mode == 0) Q[i].set = lzSet(query[i]);
        else { Gz g; Q[i].cx = (double)g.len(query[i]); }
    }
    printf("dist=%s\nn_train=%d\nn_query=%d\nk=%d\nthreads=%d\nprep_sec=%.3f\n", dist.c_str(), n, m, k, threads, prepSec);
    if (S.mode == 0) {
        size_t tot = 0;
        for (auto& s : S.sets) tot += s.size();
        printf("lz_avg_phrases=%.1f\n", (double)tot / max(n, 1));
    }

    auto write = [&](const string& name, const vector<vector<Res>>& R) {
        FILE* f = fopen((outp + "." + dist + "_" + name + ".txt").c_str(), "w");
        for (auto& row : R) {
            for (auto& r : row) fprintf(f, "%.17g %d ", r.d, r.idx);
            fprintf(f, "\n");
        }
        fclose(f);
    };

    if (doBF) {
        vector<vector<Res>> R(m);
        double t = nowSec();
#pragma omp parallel
        {
            Gz g;
#pragma omp for schedule(dynamic, 1)
            for (int q = 0; q < m; q++) {
                TopK top(k);
                for (int y = 0; y < n; y++) top.offer(distQ(S, g, Q[q], y), y);
                R[q] = top.v;
            }
        }
        printf("bf_sec=%.4f\n", nowSec() - t);
        write("bf", R);
    }
    if (doVP) {
        VPTree T;
        T.leaf = leaf;
        T.perm.resize(n);
        for (int i = 0; i < n; i++) T.perm[i] = i;
        mt19937_64 rng(seed);
        vector<double> dbuf;
        double t = nowSec();
        T.build(S, 0, n, rng, dbuf, 0);
        printf("vp_build_sec=%.3f\nvp_build_evals=%llu\nvp_nodes=%zu\n", nowSec() - t, (unsigned long long)T.buildEvals,
               T.nodes.size());
        vector<vector<Res>> R(m);
        uint64_t evals = 0;
        t = nowSec();
#pragma omp parallel reduction(+ : evals)
        {
            Gz g;
#pragma omp for schedule(dynamic, 1)
            for (int q = 0; q < m; q++) {
                TopK top(k);
                T.search(S, g, Q[q], 0, top, evals);
                R[q] = top.v;
            }
        }
        printf("vp_sec=%.4f\nvp_eval_ratio=%.6f\n", nowSec() - t, (double)evals / ((double)m * n));
        write("vp", R);
    }
    return 0;
}
