// zmknn.cpp - Exact k-NN under Ziv-Merhav cross-parsing count c(x|y)
// using a tree of generalized suffix automata (dictionary-monotone lower bounds).
//
// Usage:
//   zmknn <train.bin> <query.bin> <tree.txt> <k> <out_prefix> [--bf] [--bfea] [--threads T]
//
// File formats:
//   *.bin : uint32 n, then n records of (uint32 len, len bytes)
//   tree  : first line M (number of nodes, root = 0); then M lines:
//           id dict nchild c1 .. c_nchild ndocs d1 .. d_ndocs
//
// Output: <out_prefix>.<method>.txt, one line per query: "d1 i1 d2 i2 ... dk ik"
//         stats are printed to stdout as key=value lines.

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <unordered_map>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
static double peakMB() {
    PROCESS_MEMORY_COUNTERS pmc;
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return -1;
    return pmc.PeakWorkingSetSize / 1048576.0;
}
#elif defined(__linux__)
#include <sys/resource.h>
static double peakMB() {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru)) return -1;
    return ru.ru_maxrss / 1024.0;  // ru_maxrss is in KiB on Linux
}
#else
static double peakMB() { return -1; }
#endif

using std::vector;
using std::string;

static double nowSec() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static vector<string> readDocs(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    uint32_t n = 0;
    if (fread(&n, 4, 1, f) != 1) { fprintf(stderr, "bad file %s\n", path); exit(1); }
    vector<string> v(n);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t L = 0;
        if (fread(&L, 4, 1, f) != 1) { fprintf(stderr, "bad record %s\n", path); exit(1); }
        v[i].resize(L);
        if (L && fread(&v[i][0], 1, L, f) != L) { fprintf(stderr, "short read %s\n", path); exit(1); }
    }
    fclose(f);
    return v;
}

// ---------------------------------------------------------------------------
// Generalized suffix automaton builder (online, with the "existing transition"
// case so that the automaton recognizes exactly the union of substrings).
struct Builder {
    vector<int32_t> len, link, head;
    vector<int32_t> enext, eto;
    vector<uint8_t> ec;

    void reset() {
        len.clear(); link.clear(); head.clear();
        enext.clear(); eto.clear(); ec.clear();
        newState(0);
    }
    int newState(int l) {
        len.push_back(l); link.push_back(-1); head.push_back(-1);
        return (int)len.size() - 1;
    }
    int get(int p, int c) const {
        for (int e = head[p]; e >= 0; e = enext[e]) if (ec[e] == c) return eto[e];
        return -1;
    }
    void set(int p, int c, int t) {
        for (int e = head[p]; e >= 0; e = enext[e]) if (ec[e] == c) { eto[e] = t; return; }
        ec.push_back((uint8_t)c); eto.push_back(t); enext.push_back(head[p]);
        head[p] = (int)ec.size() - 1;
    }
    int cloneOf(int q, int l) {
        int cl = newState(l);
        link[cl] = link[q];
        for (int e = head[q]; e >= 0; e = enext[e]) {
            int c = ec[e], t = eto[e];
            ec.push_back((uint8_t)c); eto.push_back(t); enext.push_back(head[cl]);
            head[cl] = (int)ec.size() - 1;
        }
        return cl;
    }
    int extend(int last, int c) {
        int q = get(last, c);
        if (q >= 0) {
            if (len[q] == len[last] + 1) return q;
            int cl = cloneOf(q, len[last] + 1);
            link[q] = cl;
            for (int p = last; p >= 0 && get(p, c) == q; p = link[p]) set(p, c, cl);
            return cl;
        }
        int cur = newState(len[last] + 1);
        int p = last;
        while (p >= 0 && get(p, c) < 0) { set(p, c, cur); p = link[p]; }
        if (p < 0) { link[cur] = 0; return cur; }
        q = get(p, c);
        if (len[p] + 1 == len[q]) { link[cur] = q; return cur; }
        int cl = cloneOf(q, len[p] + 1);
        while (p >= 0 && get(p, c) == q) { set(p, c, cl); p = link[p]; }
        link[q] = cl; link[cur] = cl;
        return cur;
    }
    // Same greedy ZM parse as Pool::parse, directly on the (unfrozen) builder.
    int parse(const uint16_t* x, int n, int limit, uint64_t& steps) const {
        int cnt = 0, i = 0;
        while (i < n) {
            if (++cnt > limit) return cnt;
            int s = get(0, x[i]);
            int j = i + 1;
            if (s >= 0) {
                while (j < n) {
                    int t = get(s, x[j]);
                    if (t < 0) break;
                    s = t; j++;
                }
            }
            steps += (uint64_t)(j - i);
            i = j;
        }
        return cnt;
    }
};

// ---------------------------------------------------------------------------
// Frozen pool of automata: CSR transitions sorted by symbol code,
// plus a dense transition table for every root.
struct Pool {
    int D = 0;                       // dense width = sigma + 1 (last = unknown symbol)
    vector<uint32_t> off{0};
    vector<uint8_t> fc;
    vector<int32_t> ft;
    vector<int32_t> rootDense;
    int numAut = 0;

    int add(const Builder& b) {
        int base = (int)off.size() - 1;
        int ns = (int)b.len.size();
        vector<std::pair<int, int>> tmp;
        rootDense.resize((size_t)(numAut + 1) * D, -1);
        int32_t* rd = &rootDense[(size_t)numAut * D];
        for (int s = 0; s < ns; s++) {
            tmp.clear();
            for (int e = b.head[s]; e >= 0; e = b.enext[e]) tmp.push_back({b.ec[e], b.eto[e]});
            std::sort(tmp.begin(), tmp.end());
            for (auto& pr : tmp) {
                fc.push_back((uint8_t)pr.first);
                ft.push_back(pr.second + base);
                if (s == 0) rd[pr.first] = pr.second + base;
            }
            off.push_back((uint32_t)fc.size());
        }
        return numAut++;
    }
    inline int trans(int s, int c) const {
        uint32_t a = off[s], b = off[s + 1];
        if (b - a <= 8) {
            for (uint32_t i = a; i < b; i++) {
                int ci = fc[i];
                if (ci == c) return ft[i];
                if (ci > c) return -1;
            }
            return -1;
        }
        while (a < b) {
            uint32_t m = (a + b) >> 1;
            if (fc[m] < c) a = m + 1; else b = m;
        }
        return (a < off[s + 1] && fc[a] == c) ? ft[a] : -1;
    }
    size_t states() const { return off.size() - 1; }
    size_t edges() const { return fc.size(); }

    // Greedy ZM cross-parse of x against automaton `aut`.
    // Returns phrase count; stops early (returns limit+1) once count exceeds limit.
    inline int parse(const uint16_t* x, int n, int aut, int limit, uint64_t& steps) const {
        const int32_t* rd = &rootDense[(size_t)aut * D];
        int cnt = 0, i = 0;
        while (i < n) {
            if (++cnt > limit) return cnt;
            int s = rd[x[i]];
            int j = i + 1;
            if (s >= 0) {
                while (j < n) {
                    int t = trans(s, x[j]);
                    if (t < 0) break;
                    s = t; j++;
                }
            }
            steps += (uint64_t)(j - i);
            i = j;
        }
        return cnt;
    }
};

// ---------------------------------------------------------------------------
struct Node {
    int dict = 0;
    int aut = -1;
    int minIdx = INT_MAX;
    vector<int> ch;
    vector<int> docs;
};

static vector<Node> readTree(const char* path) {
    FILE* f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    int M;
    if (fscanf(f, "%d", &M) != 1) exit(1);
    vector<Node> t(M);
    for (int r = 0; r < M; r++) {
        int id, dict, nc, nd;
        if (fscanf(f, "%d %d %d", &id, &dict, &nc) != 3) { fprintf(stderr, "bad tree\n"); exit(1); }
        t[id].dict = dict;
        t[id].ch.resize(nc);
        for (int i = 0; i < nc; i++) if (fscanf(f, "%d", &t[id].ch[i]) != 1) exit(1);
        if (fscanf(f, "%d", &nd) != 1) exit(1);
        t[id].docs.resize(nd);
        for (int i = 0; i < nd; i++) if (fscanf(f, "%d", &t[id].docs[i]) != 1) exit(1);
    }
    fclose(f);
    return t;
}

static void collectDocs(const vector<Node>& t, int v, vector<int>& out) {
    for (int d : t[v].docs) out.push_back(d);
    for (int c : t[v].ch) collectDocs(t, c, out);
}
static int computeMinIdx(vector<Node>& t, int v) {
    int m = INT_MAX;
    for (int d : t[v].docs) m = std::min(m, d);
    for (int c : t[v].ch) m = std::min(m, computeMinIdx(t, c));
    return t[v].minIdx = m;
}

// ---------------------------------------------------------------------------
// Distance of a document = c(x|y) * w[y]; w = 1 (raw ZM count) or log2|y|
// (code length: each phrase is a pointer into y). Any per-document weight keeps
// the lower bounds valid: c_Q(x|y) * w[y] <= c(x|y) * w[y].
struct Res { double d; int idx; };
static inline bool lessRes(const Res& a, const Res& b) {
    return a.d < b.d || (a.d == b.d && a.idx < b.idx);
}
struct ResWorseFirst {  // max-heap on (d, idx)
    bool operator()(const Res& a, const Res& b) const { return lessRes(a, b); }
};

struct TopK {
    int k;
    std::priority_queue<Res, vector<Res>, ResWorseFirst> h;
    explicit TopK(int k_) : k(k_) {}
    bool full() const { return (int)h.size() >= k; }
    Res tau() const { return full() ? h.top() : Res{1e300, INT_MAX}; }
    // Phrase-count limit for early abandoning a doc of weight w. A parse that
    // stops above this limit has c * w > tau.d + w, hence is strictly worse.
    int limit(double w = 1.0) const {
        if (!full()) return INT_MAX - 1;
        double q = std::floor(h.top().d / w) + 1.0;
        return q >= (double)(INT_MAX - 2) ? INT_MAX - 2 : (int)q;
    }
    void offer(double d, int idx) {
        Res r{d, idx};
        if (!full()) { h.push(r); return; }
        if (lessRes(r, h.top())) { h.pop(); h.push(r); }
    }
    vector<Res> sorted() {
        vector<Res> v;
        auto c = h;
        while (!c.empty()) { v.push_back(c.top()); c.pop(); }
        std::sort(v.begin(), v.end(), lessRes);
        return v;
    }
};

struct QStats { uint64_t steps = 0, nodeEvals = 0, docEvals = 0; };

struct QItem { int lb, minIdx, node; };
struct QItemCmp {  // min-heap on (lb, minIdx)
    bool operator()(const QItem& a, const QItem& b) const {
        return a.lb > b.lb || (a.lb == b.lb && a.minIdx > b.minIdx);
    }
};

static inline bool prunable(const TopK& top, double lb, int minIdx) {
    if (!top.full()) return false;
    Res t = top.tau();
    return lb > t.d || (lb == t.d && minIdx > t.idx);
}

static vector<Res> searchTree(const Pool& P, const vector<Node>& T, const vector<int>& docAut,
                              const uint16_t* x, int n, int k, QStats& st) {
    TopK top(k);
    std::priority_queue<QItem, vector<QItem>, QItemCmp> pq;
    int lb0 = 0;
    if (T[0].dict) { lb0 = P.parse(x, n, T[0].aut, INT_MAX - 1, st.steps); st.nodeEvals++; }
    pq.push({lb0, T[0].minIdx, 0});
    while (!pq.empty()) {
        QItem it = pq.top(); pq.pop();
        if (top.full() && it.lb > top.tau().d) break;
        if (prunable(top, it.lb, it.minIdx)) continue;
        const Node& v = T[it.node];
        for (int d : v.docs) {
            if (prunable(top, it.lb, d)) continue;
            int lim = top.limit();
            int c = P.parse(x, n, docAut[d], lim, st.steps);
            st.docEvals++;
            top.offer(c, d);
        }
        for (int u : v.ch) {
            const Node& w = T[u];
            int lb = it.lb;
            if (prunable(top, lb, w.minIdx)) continue;
            if (w.dict) {
                int c = P.parse(x, n, w.aut, top.limit(), st.steps);
                st.nodeEvals++;
                lb = std::max(lb, c);
                if (prunable(top, lb, w.minIdx)) continue;
            }
            pq.push({lb, w.minIdx, u});
        }
    }
    return top.sorted();
}

static vector<Res> searchBF(const Pool& P, const vector<int>& docAut, const vector<double>& wd,
                            const uint16_t* x, int n, int k, bool earlyAbandon, QStats& st) {
    TopK top(k);
    for (int d = 0; d < (int)docAut.size(); d++) {
        int lim = earlyAbandon ? top.limit(wd[d]) : INT_MAX - 1;
        int c = P.parse(x, n, docAut[d], lim, st.steps);
        st.docEvals++;
        top.offer(c * wd[d], d);
    }
    return top.sorted();
}

// ---------------------------------------------------------------------------
// Q-gram closure filter.
// D_Q(y) = strings whose every substring of length <= Q occurs in y. D_Q(y) is
// substring-closed and contains D(y), so the greedy parse count c_Q(x|y) is a
// lower bound on c(x|y). Greedy over D_Q is a finite-state process whose state
// is min(current phrase length, Q-1); it is simulated for all documents at once
// with bitsets (one bit per document) and a bit-sliced phrase counter.
struct QIndex {
    int Q = 4, n = 0, W = 0;
    // gram key -> slot: >= 0 dense bitset slot, < 0 sparse list -(id+1)
    std::unordered_map<uint64_t, int32_t> id;
    vector<uint64_t> dense;                   // dense bitsets, W words each
    vector<vector<uint8_t>> sparse;           // delta + varint coded doc ids
    size_t nPostings = 0;

    static uint64_t key(const uint16_t* s, int m) {
        uint64_t k = (uint64_t)m << 56;
        for (int i = 0; i < m; i++) k |= (uint64_t)s[i] << (8 * i);
        return k;
    }
    static void distinctGrams(const vector<uint16_t>& s, int Q, vector<uint64_t>& ks) {
        ks.clear();
        for (int m = 2; m <= Q; m++)
            for (int i = 0; i + m <= (int)s.size(); i++) ks.push_back(key(&s[i], m));
        std::sort(ks.begin(), ks.end());
        ks.erase(std::unique(ks.begin(), ks.end()), ks.end());
    }
    // getDoc(d, buf) fills buf with the symbol codes of training doc d.
    template <class GetDoc>
    void build(int nDocs, GetDoc getDoc, int Q_, int denseDiv) {
        Q = Q_; n = nDocs; W = (n + 63) / 64;
        vector<uint64_t> ks;
        vector<uint16_t> buf;
        std::unordered_map<uint64_t, uint32_t> df;
        for (int d = 0; d < n; d++) {               // pass 1: document frequencies
            getDoc(d, buf);
            distinctGrams(buf, Q, ks);
            for (uint64_t k : ks) df[k]++;
            nPostings += ks.size();
        }
        int nd = 0, ns = 0;
        id.reserve(df.size());
        for (auto& kv : df) {
            if ((int64_t)kv.second * denseDiv >= n) id.emplace(kv.first, nd++);
            else id.emplace(kv.first, -(++ns));
        }
        df.clear();
        std::unordered_map<uint64_t, uint32_t>().swap(df);
        dense.assign((size_t)nd * W, 0);
        sparse.assign(ns, {});
        vector<int> last(ns, -1);
        for (int d = 0; d < n; d++) {               // pass 2: fill postings
            getDoc(d, buf);
            distinctGrams(buf, Q, ks);
            for (uint64_t k : ks) {
                int32_t s = id.find(k)->second;
                if (s >= 0) { dense[(size_t)s * W + (d >> 6)] |= 1ull << (d & 63); continue; }
                int sid = -s - 1;
                uint32_t delta = (uint32_t)(d - last[sid]);
                last[sid] = d;
                auto& v = sparse[sid];
                while (delta >= 128) { v.push_back((uint8_t)(delta | 128)); delta >>= 7; }
                v.push_back((uint8_t)delta);
            }
        }
        for (auto& v : sparse) v.shrink_to_fit();
    }
    size_t postings() const { return nPostings; }
    size_t denseCount() const { return W ? dense.size() / W : 0; }
    size_t sparseBytes() const { size_t s = 0; for (auto& v : sparse) s += v.size(); return s; }

    struct Post { const uint64_t* bits = nullptr; const vector<uint8_t>* list = nullptr; };
    Post lookup(const uint16_t* s, int m, int sigma) const {
        Post r;
        for (int i = 0; i < m; i++) if (s[i] >= sigma) return r;
        auto it = id.find(key(s, m));
        if (it == id.end()) return r;
        if (it->second >= 0) r.bits = &dense[(size_t)it->second * W];
        else r.list = &sparse[-it->second - 1];
        return r;
    }
    template <class F>
    static void forEach(const vector<uint8_t>& v, F f) {
        int d = -1;
        size_t i = 0;
        while (i < v.size()) {
            uint32_t x = 0;
            int sh = 0;
            while (v[i] & 128) { x |= (uint32_t)(v[i++] & 127) << sh; sh += 7; }
            x |= (uint32_t)v[i++] << sh;
            d += (int)x;
            f(d);
        }
    }

    // Computes c_Q(x|y) for every training doc y.
    void bounds(const uint16_t* x, int len, int sigma, vector<int>& out) const {
        out.assign(n, len > 0 ? 1 : 0);
        if (len <= 1) return;
        int planes = 1;
        while ((1 << planes) <= len) planes++;
        vector<uint64_t> S((size_t)Q * W, 0), NS((size_t)Q * W, 0), C((size_t)planes * W, 0);
        vector<uint64_t> cut(W);
        vector<int> extIds;
        uint64_t lastMask = (n & 63) ? ((1ull << (n & 63)) - 1) : ~0ull;
        for (int w = 0; w < W; w++) S[1 * W + w] = (w == W - 1) ? lastMask : ~0ull;  // all docs: state 1, count 1 (implicit)
        for (int p = 1; p < len; p++) {
            std::fill(NS.begin(), NS.end(), 0);
            std::fill(cut.begin(), cut.end(), 0);
            for (int l = 1; l <= Q - 1; l++) {
                const uint64_t* Sl = &S[(size_t)l * W];
                bool any = false;
                for (int w = 0; w < W; w++) if (Sl[w]) { any = true; break; }
                if (!any) continue;
                int m = std::min(l + 1, Q);
                Post P = lookup(x + p + 1 - m, m, sigma);
                uint64_t* dst = &NS[(size_t)std::min(l + 1, Q - 1) * W];
                if (P.bits) {
                    const uint64_t* pb = P.bits;
                    for (int w = 0; w < W; w++) {
                        uint64_t s = Sl[w], pw = pb[w];
                        dst[w] |= s & pw;
                        cut[w] |= s & ~pw;
                    }
                } else {
                    // Sparse or absent gram: everything in state l is cut except listed docs.
                    for (int w = 0; w < W; w++) cut[w] |= Sl[w];
                    if (P.list) {
                        extIds.clear();
                        forEach(*P.list, [&](int d) {
                            if ((Sl[d >> 6] >> (d & 63)) & 1) extIds.push_back(d);
                        });
                        for (int d : extIds) {
                            dst[d >> 6] |= 1ull << (d & 63);
                            cut[d >> 6] &= ~(1ull << (d & 63));
                        }
                    }
                }
            }
            uint64_t* one = &NS[1 * W];
            for (int w = 0; w < W; w++) {
                uint64_t c = cut[w];
                one[w] |= c;
                for (int j = 0; j < planes && c; j++) {
                    uint64_t t = C[(size_t)j * W + w] & c;
                    C[(size_t)j * W + w] ^= c;
                    c = t;
                }
            }
            S.swap(NS);
        }
        for (int d = 0; d < n; d++) {
            int v = 0;
            for (int j = 0; j < planes; j++) v |= (int)((C[(size_t)j * W + (d >> 6)] >> (d & 63)) & 1) << j;
            out[d] += v;
        }
    }
};

struct QFStats { double filterSec = 0, verifySec = 0; };

// Training documents whose suffix automata are built on demand (large collections):
// only the few candidates that survive the filter are ever indexed.
struct LazyDocs {
    const vector<string>* docs = nullptr;
    const int* code = nullptr;
    int parse(int d, const uint16_t* x, int n, int limit, uint64_t& steps, Builder& B) const {
        B.reset();
        int last = 0;
        for (unsigned char ch : (*docs)[d]) last = B.extend(last, code[ch]);
        return B.parse(x, n, limit, steps);
    }
};

// Verification without indexing the candidate: the suffix automaton of the QUERY is built
// once, the candidate y is streamed through it (matching statistics), which marks for every
// state of SAM(x) the longest member that occurs in y; the greedy parse of x then needs one
// table lookup per symbol. Cost per candidate O(|y| + |x|) with no allocation.
struct QuerySAM {
    int D = 0, ns = 0;
    vector<int32_t> tr, len, link, byLenDesc, best;
    void build(const uint16_t* x, int n, int Dw) {
        D = Dw;
        Builder B;
        B.reset();
        int last = 0;
        for (int i = 0; i < n; i++) last = B.extend(last, x[i]);
        ns = (int)B.len.size();
        tr.assign((size_t)ns * D, -1);
        for (int s = 0; s < ns; s++)
            for (int e = B.head[s]; e >= 0; e = B.enext[e]) tr[(size_t)s * D + B.ec[e]] = B.eto[e];
        len = B.len;
        link = B.link;
        vector<int> cnt(n + 2, 0);
        for (int s = 0; s < ns; s++) cnt[len[s]]++;
        for (int l = n - 1; l >= 0; l--) cnt[l] += cnt[l + 1];  // cnt[l] = #states with len >= l
        byLenDesc.assign(ns, 0);
        for (int s = 0; s < ns; s++) byLenDesc[--cnt[len[s]]] = s;  // decreasing len
        best.assign(ns, 0);
    }
    int count(const string& y, const int* code, const uint16_t* x, int n, int limit, uint64_t& steps) {
        std::fill(best.begin(), best.end(), 0);
        int v = 0, l = 0;
        for (unsigned char ch : y) {
            int c = code[ch];
            while (v && tr[(size_t)v * D + c] < 0) { v = link[v]; l = len[v]; }
            int t = tr[(size_t)v * D + c];
            if (t >= 0) { v = t; l++; } else { v = 0; l = 0; }
            if (l > best[v]) best[v] = l;
        }
        for (int s : byLenDesc)  // every member of a state that occurs makes its suffix-link class occur
            if (best[s] > 0 && s) { int p = link[s]; if (p && best[p] < len[p]) best[p] = len[p]; }
        steps += y.size();
        int cnt = 0, i = 0;
        while (i < n) {
            if (++cnt > limit) return cnt;
            int s = 0, j = i;
            while (j < n) {
                int t = tr[(size_t)s * D + x[j]];
                if (best[t] < j + 1 - i) break;
                s = t; j++;
            }
            if (j == i) j = i + 1;
            steps += (uint64_t)(j - i);
            i = j;
        }
        return cnt;
    }
};

static vector<Res> searchQF(const Pool& P, const QIndex& QI, const vector<int>& docAut,
                            const vector<double>& wd, const uint16_t* x, int n, int k, int sigma,
                            QStats& st, QFStats& qs, const LazyDocs* lazy = nullptr, bool oldLazy = false) {
    Builder LB;
    QuerySAM QS;
    bool qsBuilt = false;
    double t0 = nowSec();
    vector<int> cq;
    QI.bounds(x, n, sigma, cq);
    int N = (int)cq.size();
    vector<double> lb(N);
    for (int d = 0; d < N; d++) lb[d] = cq[d] * wd[d];
    vector<int> order(N);
    for (int d = 0; d < N; d++) order[d] = d;
    auto cmp = [&](int a, int b) { return lb[a] < lb[b] || (lb[a] == lb[b] && a < b); };
    double t1 = nowSec();
    TopK top(k);
    // Lazy sort: bring the next batch of smallest (lb, idx) to the front, verify, grow batch.
    size_t done = 0, batch = (size_t)std::max(64, 8 * k);
    bool stop = false;
    while (!stop && done < (size_t)N) {
        size_t end = std::min((size_t)N, done + batch);
        std::partial_sort(order.begin() + done, order.begin() + end, order.end(), cmp);
        for (size_t j = done; j < end; j++) {
            int d = order[j];
            if (prunable(top, lb[d], d)) { stop = true; break; }  // order is lexicographic in (lb, idx)
            int lim = top.limit(wd[d]);
            int c;
            if (!lazy) c = P.parse(x, n, docAut[d], lim, st.steps);
            else if (oldLazy) c = lazy->parse(d, x, n, lim, st.steps, LB);
            else {
                if (!qsBuilt) { QS.build(x, n, sigma + 1); qsBuilt = true; }
                c = QS.count((*lazy->docs)[d], lazy->code, x, n, lim, st.steps);
            }
            st.docEvals++;
            top.offer(c * wd[d], d);
        }
        done = end;
        batch *= 4;
    }
    qs.filterSec += t1 - t0;
    qs.verifySec += nowSec() - t1;
    return top.sorted();
}

// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: zmknn train.bin query.bin tree.txt|- k out_prefix [--bf] [--bfea] [--qf Q] [--dense-div D] [--weight raw|log2len|log2max] [--dump] [--lazy [--lazy-rebuild]] [--bf-chunk N] [--threads T]\n");
        return 1;
    }
    const char* trainPath = argv[1];
    const char* queryPath = argv[2];
    const char* treePath = argv[3];
    int k = atoi(argv[4]);
    string outPrefix = argv[5];
    bool doBF = false, doBFEA = false, dump = false, lazy = false, lazyRebuild = false, tight = false;
    vector<int> ks;
    int bfChunk = 50000;
    string weightMode = "raw";
    int threads = 1, qf = 0, denseDiv = 64;
    for (int i = 6; i < argc; i++) {
        if (!strcmp(argv[i], "--bf")) doBF = true;
        else if (!strcmp(argv[i], "--bfea")) doBFEA = true;
        else if (!strcmp(argv[i], "--lazy-rebuild")) lazyRebuild = true;
        else if (!strcmp(argv[i], "--dump")) dump = true;
        else if (!strcmp(argv[i], "--lazy")) lazy = true;
        else if (!strcmp(argv[i], "--bf-chunk") && i + 1 < argc) bfChunk = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--weight") && i + 1 < argc) weightMode = argv[++i];
        else if (!strcmp(argv[i], "--qf") && i + 1 < argc) qf = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dense-div") && i + 1 < argc) denseDiv = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tight")) tight = true;
        else if (!strcmp(argv[i], "--ks") && i + 1 < argc) {
            for (char* t = strtok(argv[++i], ","); t; t = strtok(nullptr, ",")) ks.push_back(atoi(t));
        }
    }
    if (tight && !qf) { fprintf(stderr, "--tight needs --qf\n"); return 1; }
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif

    double t0 = nowSec();
    vector<string> train = readDocs(trainPath);
    vector<string> query = readDocs(queryPath);
    bool useTree = strcmp(treePath, "-") != 0;
    vector<Node> T;
    if (useTree) {
        T = readTree(treePath);
        computeMinIdx(T, 0);
    }
    if (weightMode != "raw" && weightMode != "log2len" && weightMode != "log2max") {
        fprintf(stderr, "unknown --weight %s\n", weightMode.c_str());
        return 1;
    }
    if (useTree && weightMode != "raw") {
        fprintf(stderr, "the union tree supports only --weight raw\n");
        return 1;
    }

    // Symbol codes: training symbols ranked by frequency; unseen symbols -> sigma.
    uint64_t freq[256] = {0};
    uint64_t trainChars = 0;
    for (auto& s : train) { for (unsigned char ch : s) freq[ch]++; trainChars += s.size(); }
    int order[256];
    for (int i = 0; i < 256; i++) order[i] = i;
    std::sort(order, order + 256, [&](int a, int b) { return freq[a] > freq[b] || (freq[a] == freq[b] && a < b); });
    int code[256];
    int sigma = 0;
    for (int i = 0; i < 256; i++) if (freq[order[i]]) code[order[i]] = sigma++;
    for (int i = 0; i < 256; i++) if (!freq[i]) code[i] = sigma;

    // Per-document weights: raw = 1; log2len = log2|y|; log2max = log2 max(|y|, sigma),
    // i.e. a phrase never costs less than a literal symbol (no gain from tiny/empty y).
    vector<double> wd(train.size(), 1.0);
    for (size_t d = 0; d < train.size(); d++) {
        double L = (double)train[d].size();
        if (weightMode == "log2len") wd[d] = std::log2(std::max(L, 2.0));
        else if (weightMode == "log2max") wd[d] = std::log2(std::max(L, (double)std::max(sigma, 2)));
    }

    auto encode = [&](const string& s) {
        vector<uint16_t> v(s.size());
        for (size_t i = 0; i < s.size(); i++) v[i] = (uint16_t)code[(unsigned char)s[i]];
        return v;
    };

    Pool P;
    P.D = sigma + 1;
    Builder B;
    if (lazy && (useTree || dump)) {
        fprintf(stderr, "--lazy cannot be combined with a tree or --dump\n");
        return 1;
    }
    LazyDocs lazyDocs;
    lazyDocs.docs = &train;
    lazyDocs.code = code;

    // Per-document automata (skipped in --lazy mode).
    double tb = nowSec();
    vector<int> docAut(lazy ? 0 : train.size());
    for (size_t d = 0; d < docAut.size(); d++) {
        B.reset();
        int last = 0;
        for (unsigned char ch : train[d]) last = B.extend(last, code[ch]);
        docAut[d] = P.add(B);
    }
    double tDocAut = nowSec() - tb;
    size_t docStates = P.states(), docEdges = P.edges();

    // Node (generalized) automata.
    tb = nowSec();
    int nDictNodes = 0;
    for (size_t v = 0; v < T.size(); v++) {
        if (!T[v].dict) continue;
        vector<int> ds;
        collectDocs(T, (int)v, ds);
        B.reset();
        for (int d : ds) {
            int last = 0;
            for (unsigned char ch : train[d]) last = B.extend(last, code[ch]);
        }
        T[v].aut = P.add(B);
        nDictNodes++;
    }
    double tNodeAut = nowSec() - tb;

    vector<vector<uint16_t>> Q(query.size());
    uint64_t queryChars = 0;
    for (size_t i = 0; i < query.size(); i++) { Q[i] = encode(query[i]); queryChars += Q[i].size(); }

    printf("n_train=%zu\nn_query=%zu\ntrain_chars=%llu\nquery_chars=%llu\nsigma=%d\nk=%d\nthreads=%d\n",
           train.size(), query.size(), (unsigned long long)trainChars, (unsigned long long)queryChars,
           sigma, k, threads);
    printf("tree_nodes=%zu\ndict_nodes=%d\n", T.size(), nDictNodes);
    printf("build_doc_aut_sec=%.3f\nbuild_node_aut_sec=%.3f\n", tDocAut, tNodeAut);
    printf("doc_states=%zu\ndoc_edges=%zu\nnode_states=%zu\nnode_edges=%zu\n", docStates, docEdges,
           P.states() - docStates, P.edges() - docEdges);
    QIndex QI;
    if (qf) {
        tb = nowSec();
        QI.build((int)train.size(), [&](int d, vector<uint16_t>& buf) {
            const string& s = train[d];
            buf.resize(s.size());
            for (size_t i = 0; i < s.size(); i++) buf[i] = (uint16_t)code[(unsigned char)s[i]];
        }, qf, denseDiv);
        printf("qf_Q=%d\nqf_build_sec=%.3f\nqf_grams=%zu\nqf_postings=%zu\nqf_dense=%zu\nqf_dense_mb=%.1f\n"
               "qf_sparse_mb=%.1f\n", qf, nowSec() - tb, QI.id.size(), QI.postings(), QI.denseCount(),
               QI.dense.size() * 8.0 / 1048576.0, QI.sparseBytes() / 1048576.0);
    }
    fflush(stdout);

    auto runMethod = [&](const char* name, int method) {
        int nq = (int)Q.size();
        vector<vector<Res>> R(nq);
        vector<QStats> S(nq);
        vector<QFStats> F(nq);
        double ts = nowSec();
#pragma omp parallel for schedule(dynamic, 4)
        for (int i = 0; i < nq; i++) {
            const uint16_t* x = Q[i].data();
            int n = (int)Q[i].size();
            if (method == 0) R[i] = searchTree(P, T, docAut, x, n, k, S[i]);
            else if (method == 3) R[i] = searchQF(P, QI, docAut, wd, x, n, k, sigma, S[i], F[i], lazy ? &lazyDocs : nullptr, lazyRebuild);
            else R[i] = searchBF(P, docAut, wd, x, n, k, method == 2, S[i]);
        }
        double el = nowSec() - ts;
        uint64_t steps = 0, ne = 0, de = 0;
        double fs = 0, vs = 0;
        for (auto& s : S) { steps += s.steps; ne += s.nodeEvals; de += s.docEvals; }
        for (auto& f : F) { fs += f.filterSec; vs += f.verifySec; }
        printf("%s_sec=%.4f\n%s_steps=%llu\n%s_node_evals=%llu\n%s_doc_evals=%llu\n", name, el, name,
               (unsigned long long)steps, name, (unsigned long long)ne, name, (unsigned long long)de);
        if (method == 3) printf("%s_filter_sec=%.4f\n%s_verify_sec=%.4f\n", name, fs, name, vs);
        fflush(stdout);
        string fn = outPrefix + "." + name + ".txt";
        FILE* f = fopen(fn.c_str(), "w");
        for (int i = 0; i < nq; i++) {
            for (size_t j = 0; j < R[i].size(); j++) fprintf(f, j ? " %.17g %d" : "%.17g %d", R[i][j].d, R[i][j].idx);
            fprintf(f, "\n");
        }
        fclose(f);
    };

    if (dump) {
        // Full matrices: fwd[i][d] = c(query_i | train_d), rev[i][d] = c(train_d | query_i).
        int nq = (int)Q.size(), n = (int)train.size();
        vector<int16_t> M((size_t)nq * n);
        double td = nowSec();
#pragma omp parallel for schedule(dynamic, 4)
        for (int i = 0; i < nq; i++) {
            uint64_t s = 0;
            for (int d = 0; d < n; d++)
                M[(size_t)i * n + d] = (int16_t)P.parse(Q[i].data(), (int)Q[i].size(), docAut[d], INT_MAX - 1, s);
        }
        string fn = outPrefix + ".fwd.i16";
        FILE* f = fopen(fn.c_str(), "wb");
        fwrite(M.data(), 2, M.size(), f);
        fclose(f);
        Pool PQ;
        PQ.D = sigma + 1;
        vector<int> qAut(nq);
        for (int i = 0; i < nq; i++) {
            B.reset();
            int last = 0;
            for (uint16_t c : Q[i]) last = (c < sigma) ? B.extend(last, c) : 0;  // unseen symbol = separator
            qAut[i] = PQ.add(B);
        }
        vector<vector<uint16_t>> enc(n);
        for (int d = 0; d < n; d++) enc[d] = encode(train[d]);
#pragma omp parallel for schedule(dynamic, 4)
        for (int i = 0; i < nq; i++) {
            uint64_t s = 0;
            for (int d = 0; d < n; d++)
                M[(size_t)i * n + d] = (int16_t)PQ.parse(enc[d].data(), (int)enc[d].size(), qAut[i], INT_MAX - 1, s);
        }
        fn = outPrefix + ".rev.i16";
        f = fopen(fn.c_str(), "wb");
        fwrite(M.data(), 2, M.size(), f);
        fclose(f);
        printf("dump_sec=%.3f\n", nowSec() - td);
        fflush(stdout);
    }

    // Brute force over training chunks (for collections whose automata do not fit in
    // memory at once). Each query keeps its top-k across chunks, so early abandoning
    // is as strong as in the unchunked scan. Only parsing time is reported as *_sec;
    // automaton construction is reported separately.
    auto runChunkedBF = [&](const char* name, bool earlyAbandon) {
        int nq = (int)Q.size(), n = (int)train.size();
        vector<TopK> tops(nq, TopK(k));
        vector<QStats> S(nq);
        double parseSec = 0, buildSec = 0;
        for (int s0 = 0; s0 < n; s0 += bfChunk) {
            int s1 = std::min(n, s0 + bfChunk);
            double tb0 = nowSec();
            Pool PC;
            PC.D = sigma + 1;
            vector<int> aut(s1 - s0);
            for (int d = s0; d < s1; d++) {
                B.reset();
                int last = 0;
                for (unsigned char ch : train[d]) last = B.extend(last, code[ch]);
                aut[d - s0] = PC.add(B);
            }
            double tp0 = nowSec();
            buildSec += tp0 - tb0;
#pragma omp parallel for schedule(dynamic, 4)
            for (int i = 0; i < nq; i++) {
                const uint16_t* x = Q[i].data();
                int len = (int)Q[i].size();
                for (int d = s0; d < s1; d++) {
                    int lim = earlyAbandon ? tops[i].limit(wd[d]) : INT_MAX - 1;
                    int c = PC.parse(x, len, aut[d - s0], lim, S[i].steps);
                    S[i].docEvals++;
                    tops[i].offer(c * wd[d], d);
                }
            }
            parseSec += nowSec() - tp0;
        }
        uint64_t steps = 0, de = 0;
        for (auto& s : S) { steps += s.steps; de += s.docEvals; }
        printf("%s_sec=%.4f\n%s_build_sec=%.4f\n%s_steps=%llu\n%s_node_evals=0\n%s_doc_evals=%llu\n", name, parseSec,
               name, buildSec, name, (unsigned long long)steps, name, name, (unsigned long long)de);
        fflush(stdout);
        string fn = outPrefix + "." + name + ".txt";
        FILE* f = fopen(fn.c_str(), "w");
        for (int i = 0; i < nq; i++) {
            vector<Res> r = tops[i].sorted();
            for (size_t j = 0; j < r.size(); j++) fprintf(f, j ? " %.17g %d" : "%.17g %d", r[j].d, r[j].idx);
            fprintf(f, "\n");
        }
        fclose(f);
    };

    if (tight) {
        // Bound tightness: for every query and training doc, the true count c (query-side
        // verifier, no early abandoning) and three lower bounds from the same index:
        // [0] c, [1] c_Q (this paper), [2] 1 + greedy stabbing number of the absent Q-grams
        // (disjoint absent Q-grams), [3] 1 + ceil(#absent Q-gram positions / (Q-1)) (count filter).
        int nq = (int)Q.size(), n = (int)train.size();
        vector<int32_t> M((size_t)nq * 4 * n);
        double tt = nowSec();
#pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < nq; i++) {
            const uint16_t* x = Q[i].data();
            int len = (int)Q[i].size();
            int32_t* row = &M[(size_t)i * 4 * n];
            int base = len > 0 ? 1 : 0;
            if (len > 0) {
                QuerySAM QS;
                QS.build(x, len, sigma + 1);
                uint64_t stp = 0;
                for (int d = 0; d < n; d++) row[d] = QS.count(train[d], code, x, len, INT_MAX - 1, stp);
            }
            vector<int> cq;
            QI.bounds(x, len, sigma, cq);
            for (int d = 0; d < n; d++) row[n + d] = cq[d];
            vector<int> A(n, 0), stab(n, 0), lastPt(n, -1);
            vector<char> pres(n);
            for (int p = 0; p + qf <= len; p++) {
                QIndex::Post P = QI.lookup(x + p, qf, sigma);
                if (P.bits) {
                    for (int d = 0; d < n; d++) pres[d] = (char)((P.bits[d >> 6] >> (d & 63)) & 1);
                } else {
                    std::fill(pres.begin(), pres.end(), 0);
                    if (P.list) QIndex::forEach(*P.list, [&](int d) { pres[d] = 1; });
                }
                for (int d = 0; d < n; d++) {
                    if (pres[d]) continue;
                    A[d]++;
                    if (lastPt[d] <= p) { lastPt[d] = p + qf - 1; stab[d]++; }
                }
            }
            for (int d = 0; d < n; d++) {
                row[2 * n + d] = base + stab[d];
                row[3 * n + d] = base + (A[d] + qf - 2) / (qf - 1);
            }
        }
        string fn = outPrefix + ".tight.i32";
        FILE* f = fopen(fn.c_str(), "wb");
        fwrite(M.data(), 4, M.size(), f);
        fclose(f);
        printf("tight_sec=%.3f\n", nowSec() - tt);
        fflush(stdout);
    }

    printf("peak_mb_after_build=%.1f\n", peakMB());
    if (!ks.empty()) {
        // k sweep on one index: q-filter for every k first (peak memory = deployed search),
        // then brute force with early abandoning for every k.
        for (int kk : ks) { k = kk; runMethod(("qf_k" + std::to_string(kk)).c_str(), 3); }
        printf("peak_mb_after_qf=%.1f\n", peakMB());
        if (doBFEA)
            for (int kk : ks) {
                k = kk;
                string nm = "bfea_k" + std::to_string(kk);
                if (lazy) runChunkedBF(nm.c_str(), true); else runMethod(nm.c_str(), 2);
            }
        printf("total_sec=%.3f\n", nowSec() - t0);
        return 0;
    }
    if (useTree) runMethod("tree", 0);
    if (qf) { runMethod("qf", 3); printf("peak_mb_after_qf=%.1f\n", peakMB()); }
    if (lazy) {
        if (doBFEA) runChunkedBF("bfea", true);
        if (doBF) runChunkedBF("bf", false);
    } else {
        if (doBFEA) runMethod("bfea", 2);
        if (doBF) runMethod("bf", 1);
    }
    printf("total_sec=%.3f\n", nowSec() - t0);
    return 0;
}
