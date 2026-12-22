// At arrival, Engine::hit is this request's resident fraction on that engine.
// Both placement draws use this snapshot, not the later execution-time reuse.
using PDDraw = int (*)(double, int, int, int*);
static PDDraw pd_draw = nullptr;
extern "C" void set_pd_draw(PDDraw f) { pd_draw = f; }

struct Selectors {
    static constexpr int split = 24576;
    static constexpr double service_hit_weight = 10., engine_hit_weight = 20.;
    // Balanced sees completed uncached tokens in the current 5s bin plus five
    // prior bins. IDs avoid stale observations after a long idle gap.
    struct Bin { int id = -1; long long tokens[max_services] = {}; } bins[6];
    std::vector<int> ids;
    std::vector<double> score, centers, affinity, weights;

    // Call once on the final chunk, using the entire input minus actual reuse.
    void observe(double now, int s, int uncached) {
        int current = int(now/5000);
        auto &bin = bins[current % 6];
        if (bin.id != current) { bin = {}; bin.id = current; }
        bin.tokens[s] += uncached;
    }

    static int lottery(const int *order, const double *shares, int count, double u) {
        double total = 0;
        for (int i=0; i<count; ++i) total += shares[i];
        double t = u*total;
        for (int i=0; i<count; ++i) if ((t-=shares[i]) < 0) return order[i];
        return order[count-1];
    }

    int balanced(int services, double u, double now, const double *hits, double best) const {
        const int current = int(now/5000);
        long long tokens[max_services] = {};
        for (auto &bin : bins) if (bin.id > current-6 && bin.id <= current)
            for (int i=0;i<services;++i) tokens[i] += bin.tokens[i];
        const long long sum = std::accumulate(tokens,tokens+services,0LL);
        const double target = 1./services;
        const double alpha = std::clamp((best-.25)/.30, 0., 1.);
        int indices[max_services];
        std::iota(indices,indices+services,0);
        double shares[max_services];
        for (int i=0;i<services;++i) {
            const double actual = sum ? double(tokens[i])/sum : target;
            const double dev = std::clamp((target-actual)/target,-1.,1.);
            const double exponent = alpha*service_hit_weight*hits[i] + (1-alpha)*2*dev;
            shares[i] = target*std::pow(2.,exponent);
        }
        return lottery(indices,shares,services,u);
    }

    static double scale(double n) { return n/(n+10000.); }
    static double length_affinity(int n, bool longer, double best, const Settings &cfg) {
        double x = scale(n), a = scale(longer ? cfg.min_long : 0);
        double lo = scale(longer ? cfg.prefer_split : 1), hi = longer ? 1. : scale(cfg.prefer_split);
        if (x<=lo) return (x-a)/(lo-a);
        if (x<=hi) return 1.-(1.-best)*(x-lo)/(hi-lo);
        // Only a short service has a finite upper endpoint.
        return best*(scale(cfg.max_short)-x)/(scale(cfg.max_short)-hi);
    }

    int service(const Input &r, const Settings &cfg, const Engine *e, const Queue *q,
                double now, Usage &usage) const {
        const int policy=cfg.traffic, n=cfg.engines, services=cfg.services;
        const double u = r.service_draw;
        if (policy==0) return int(u*services);
        if (policy==6 || policy==7) {
            // The request schema carries neither user nor session keys.
            ++usage.fallback;
            return int(u*services);
        }
        double hits[max_services] = {}, loads[max_services] = {}, best = 0.;
        for (int s=0;s<services;++s) {
            int pending = 0;
            bool queued = false;
            for (int i=s*n; i<(s+1)*n; ++i) {
                if (policy!=3) hits[s] = std::max(hits[s],e[i].hit);
                if (policy==3 && !q[i].empty()) queued = true;
                pending += int(e[i].prefills.size());
            }
            loads[s] = double(pending)/(n*cfg.max_prefills);
            if (policy==3 && loads[s]<.6 && !queued) return s;
            best = std::max(best,hits[s]);
        }
        if (policy==3) { ++usage.fallback; return int(u*services); }
        if (policy==5) return balanced(services,u,now,hits,best);

        int order[max_services], count = 0;
        double shares[max_services], peak = -infinity;
        if (policy==4) {
            // Pure suppresses all lower-scoring services on a full hit.
            for (int s=0;s<services;++s) {
                if (best>=1. && hits[s]!=best) continue;
                order[count] = s;
                shares[count++] = best>=1. ? 1. : std::pow(2.,service_hit_weight*hits[s]);
            }
            return lottery(order,shares,count,u);
        }
        if (policy!=1 && policy!=2) throw std::runtime_error("unrecognized traffic policy");
        for (int s=0;s<services;++s) {
            double z = 20*(1-loads[s]) + service_hit_weight*hits[s];
            if (policy==2) {
                const bool longer = cfg.long_mask & (1<<s);
                if (longer ? r.input < cfg.min_long : r.input > cfg.max_short) continue;
                if (loads[s]>.6 && (longer ? r.input < cfg.prefer_split : r.input > cfg.prefer_split)) continue;
                // The global best includes services filtered out for length.
                z += cfg.affinity_weight*length_affinity(r.input,longer,best,cfg);
            }
            order[count] = s;
            shares[count++] = z;
            peak = std::max(peak,z);
        }
        if (!count) throw std::runtime_error("no eligible service");
        for (int i=0;i<count;++i) shares[i] = std::pow(2.,shares[i]-peak);
        return lottery(order,shares,count,u);
    }

    static int owner(int bucket, int n) {
        int width = 1000/n, extra = 1000%n, cap = (width+1)*extra;
        return bucket<cap ? bucket/(width+1) : extra+(bucket-cap)/width;
    }

    int pd(const Engine *e, const Settings &cfg, double draw) {
        int n=cfg.engines, low=INT_MAX;
        auto penalty = [&](int i) {
            return e[i].running()+int(e[i].prefills.size())+e[i].prefill_tokens;
        };
        for (int i=0;i<n;i++) {
            if (int(e[i].prefills.size())<cfg.max_prefills && e[i].prefill_tokens<cfg.prefill_tokens)
                ids.push_back(i);
            low=std::min(low,penalty(i));
        }
        if (ids.empty()) for (int i=0;i<n;++i) if (penalty(i)==low) ids.push_back(i);
        int size=int(ids.size()), k=std::min(size,std::clamp(int(std::ceil(size*.1)),3,16));
        int positions[16];
        if (size>k && (!pd_draw || !pd_draw(draw,size,k,positions)))
            throw std::runtime_error("failed to sample PD positions");
        auto rank = [&](int i) {
            return std::make_tuple(e[i].prefills.size(),e[i].running(),e[i].prefill_tokens,i);
        };
        int best=-1;
        for (int j=0;j<k;++j) {
            int i=ids[k<size ? positions[j] : j];
            if (best<0 || rank(i)<rank(best)) best=i;
        }
        return best;
    }

    void cache_scores(const Engine *e, const Settings &cfg) {
        int n=cfg.engines;
        for (int i=0;i<n;++i) ids.push_back(i);
        auto filter = [&](auto value, int limit) {
            int least=INT_MAX;
            for (auto i : ids) least=std::min(least,value(i));
            ids.erase(std::remove_if(ids.begin(),ids.end(),[&](int i) {
                return value(i)>=limit && value(i)!=least;
            }),ids.end());
        };
        filter([&](int i){return int(e[i].prefills.size());},cfg.max_prefills);
        filter([&](int i){return e[i].prefill_tokens;},cfg.prefill_tokens);
        for (int i:ids) score[i] = engine_hit_weight*e[i].hit - e[i].running();
    }

    void length_scores(const Engine *e, const Queue *q, int tokens, int n) {
        if (int(centers.size())!=n) {
            centers.clear();
            for (int i=0;i<n;++i) centers.push_back(split*std::pow(4.,double(i)/n));
            affinity.resize(n);
        }
        double lo=infinity, hi=-infinity;
        int wlo=INT_MAX, whi=0, tlo=INT_MAX, thi=0;
        for (int i=0;i<n;++i) {
            double a = .5 - std::abs(tokens-centers[i])/(2*split);
            affinity[i]=a; lo=std::min(lo,a); hi=std::max(hi,a);
            int w=e[i].running()+int(q[i].size()), t=e[i].tokens/10000;
            wlo=std::min(wlo,w); whi=std::max(whi,w);
            tlo=std::min(tlo,t); thi=std::max(thi,t);
            if (q[i].size()<2) ids.push_back(i);
        }
        if (ids.empty()) for (int i=0;i<n;++i) ids.push_back(i);
        for (int i:ids) {
            double a=(affinity[i]-lo)/std::max(hi-lo,1e-9);
            double w=(e[i].running()+int(q[i].size())-wlo)/std::max(double(whi-wlo),1e-9);
            double t=(e[i].tokens/10000-tlo)/std::max(double(thi-tlo),1e-9);
            score[i]=a-w-t;
        }
    }

    int bucket(const Input &r, const Settings &cfg, const Engine *e, const Queue *q,
               double, Usage &usage) {
        const int p=cfg.policy, n=cfg.engines;
        if (p==Sticky || p==Isolated) {
            ++usage.random_bucket;
            const int ab=int(r.bucket_draw*1000);
            if (p==Sticky || n==1) return owner(ab,n);
            int large=std::min(n-1,std::max(1,int(n*.1)));
            return r.input>split ? owner(ab,large) : large+owner(ab,n-large);
        }
        ids.clear();
        if (p==PD) return pd(e,cfg,r.bucket_draw);
        score.resize(n);
        if (p==Length) length_scores(e,q,r.input,n);
        else if (p==Cache || p==Multi) cache_scores(e,cfg);
        else throw std::runtime_error("unrecognized bucket policy");
        int k=std::min(int(ids.size()),std::max(5,int(std::sqrt(n))));
        std::partial_sort(ids.begin(),ids.begin()+k,ids.end(),[&](int a,int b) {
            return score[a]==score[b] ? a<b : score[a]>score[b];
        });
        double peak=score[ids[0]];
        weights.resize(k);
        std::sort(ids.begin(),ids.begin()+k);
        for (int j=0;j<k;++j)
            weights[j]=std::pow(p==Length ? std::exp(1.) : 2.,score[ids[j]]-peak);
        return lottery(ids.data(),weights.data(),k,r.bucket_draw);
    }
};
