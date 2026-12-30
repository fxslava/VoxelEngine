#pragma once
#include "core/graphicsOptions.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

namespace wave6::streaming {
// Stable policy contract shared by all native GPU generators. The GPU side
// consumes the strategy ID and bias in geoPlan and GatherSamples.
enum class Policy : unsigned { Legacy, ProximityFirst, CoverageFirst, MotionAdaptive };
struct Options {
    Policy policy=Policy::CoverageFirst;
    unsigned targetUs=600;
    float headroom=.78f, maxBias=3.5f, speed=36.f, turn=1.8f, response=.09f;
    static Policy parse(const std::string& value) {
        if(value=="Legacy")return Policy::Legacy;
        if(value=="ProximityFirst")return Policy::ProximityFirst;
        if(value=="CoverageFirst")return Policy::CoverageFirst;
        if(value=="MotionAdaptive")return Policy::MotionAdaptive;
        throw std::invalid_argument("Unknown material scheduling strategy");
    }
    static Options environment() {
        Options o;
        if(const auto* v=std::getenv("ISOLITH_GEO_STRATEGY")) o.policy=parse(v);
        o.targetUs=core::graphicsOption("ISOLITH_GEO_BUDGET_US",600,0,5000);
        o.headroom=.01f*core::graphicsOption("ISOLITH_GEO_UTIL_PCT",78,30,99);
        o.maxBias=.01f*core::graphicsOption("ISOLITH_GEO_BIAS_CENTI",350,0,400);
        o.speed=float(core::graphicsOption("ISOLITH_GEO_SPEED_MPS",36,1,10000));
        o.turn=.01f*core::graphicsOption("ISOLITH_GEO_TURN_CENTI",180,1,10000);
        o.response=.001f*core::graphicsOption("ISOLITH_GEO_RECOVERY_MS",90,5,5000);
        return o;
    }
};
struct Observation {
    float linear=0,angular=0,pixels=0,dt=0;
};
struct Decision {
    Policy policy=Policy::Legacy;
    unsigned targetUs=0,capacity=0;
    float estimate=0,bias=0;
    Observation motion;
    unsigned previous=0,raw=0,limited=0,afterBand=0;
    float availableUs=0;
};
class Strategy {
public:
    virtual ~Strategy()=default;
    virtual float desired(const Options&,const Observation&,float,bool) const=0;
};
class FullDensity final : public Strategy {
public:
    float desired(const Options&,const Observation&,float,bool) const override { return 0; }
};
class MotionAdaptive final : public Strategy {
public:
    float desired(const Options& o,const Observation& m,float grant,bool moving) const override {
        // A projected 10 m reference plane complements translation and rotation.
        // More work available per frame allows gentler coarsening.
        float demand=std::max({m.linear/o.speed,m.angular/o.turn,m.pixels/6000.f});
        float threshold=moving?.015f:.035f;
        if(demand<=threshold) return 0;
        float rate=(demand-threshold)*std::clamp(std::sqrt(4096.f/std::max(grant,1.f)),.6f,2.f);
        return o.maxBias*std::min(1.f,std::log2(1.f+rate)/2.f);
    }
};
// BrushFirst has a separate allowance. Retired direct-queue observations
// affect future grants only. GPU page ownership never depends on CPU feedback.
class BrushFirst {
    using U=unsigned;
    float bakePerPage=4.f, preparePerPage=.45f, cameraPerPage=4.f, invalidation=80.f, recentCamera=566.f;
    static void update(float& mean,float sample) {
        if(std::isfinite(sample) && sample>0)
            mean+=std::clamp(sample-mean,-mean*.40f,mean*3.f)*(sample>mean?.55f:.15f);
    }
public:
    const U generationUs=core::graphicsOption("ISOLITH_GEO_EDIT_US",3000,100,8000);
    const U preparationUs=core::graphicsOption("ISOLITH_GEO_EDIT_PREP_US",800,100,5000);
    const U combinedUs=core::graphicsOption("ISOLITH_GEO_TOTAL_US",6500,500,16000);
    // Keep room for the original camera policy. When a frame is over
    // target still make bounded forward progress on the oldest dirty set.
    U grant(U camera,U limit,bool fresh) const {
        if(camera>=limit) return 0;
        const float tag=fresh?invalidation:0.f;
        const float bake=.88f*generationUs/std::max(.05f,bakePerPage);
        const float prepare=(preparationUs-std::min(.75f*preparationUs,tag))/std::max(.02f,preparePerPage);
        const float cameraReserve=std::min(float(camera),std::max(32.f,recentCamera));
        const float total=(combinedUs-cameraReserve*cameraPerPage-tag)/std::max(.07f,bakePerPage+preparePerPage);
        return std::min(limit-camera,U(std::max(1.f,std::min({bake,prepare,std::max(8.f,total)}))));
    }
    void retire(U camera,U edited,float cameraUs,float editUs,float detailUs,float tagUs) {
        const float detail=detailUs/std::max(1u,camera+edited);
        recentCamera+=.3f*(float(camera)-recentCamera);
        if(camera>=32) update(cameraPerPage,cameraUs/camera+detail);
        if(tagUs>0) update(invalidation,tagUs);
        if(edited) {
            update(bakePerPage,editUs/edited);
            update(preparePerPage,detail);
        }
    }
};

class Controller {
    using Clock=std::chrono::steady_clock;
    Clock::time_point last{};
    Options options;
    unsigned fixedUs=0;
    std::string liveFile;
    FullDensity full;
    MotionAdaptive adaptive;
    bool moving=false;
    float bias=0,estimate=.22f;
    unsigned prior=0;
    // A malformed or partially written update leaves the last policy intact.
    void refresh() {
        if(liveFile.empty()) return;
        std::ifstream input(liveFile);
        Options next=options;
        std::string policy;
        if(!(input>>policy>>next.targetUs>>next.maxBias>>next.speed>>next.turn>>next.response>>next.headroom)) return;
        if(next.targetUs<100 || next.targetUs>5000 || !(next.maxBias>=0 && next.maxBias<=4 &&
           next.speed>=1 && next.speed<=10000 && next.turn>0 && next.turn<=100 &&
           next.response>=.005f && next.response<=5 && next.headroom>=.3f && next.headroom<=.99f)) return;
        try { next.policy=Options::parse(policy); } catch(const std::invalid_argument&) { return; }
        options=next;
    }
public:
    void initialize(bool unifiedMemory=false) {
        // UMA cold starts compete with scene uploads and physics. The first
        // grants precede retired observations. Start at ~150 instead of
        // ~2,060 pages, then use the normal 12.5% CoverageFirst ramp.
        if(unifiedMemory) estimate=3.f;
        options=Options::environment();
        fixedUs=core::graphicsOption("ISOLITH_GEO_TICK_US",0,0,1000000);
        if(const auto* file=std::getenv("ISOLITH_GEO_POLICY_FILE"))liveFile=file;
        refresh();
    }
    const Options& configuration() const { return options; }
    float traceEstimate() const { return estimate; }
    void retire(unsigned pages,float us,unsigned grant,unsigned budget) {
        if(!budget || pages<128 || !std::isfinite(us) || us<=0) return;
        // Never learn an artificially low marginal cost from an idle dispatch.
        // Charge a small fixed cost separately. React faster to overshoot.
        float sample=std::clamp((us-15.f)/float(pages),.025f,.8f);
        if(pages<grant/4 && sample<estimate) return;
        const float weight=sample>estimate ? (us>float(budget)?.55f:.28f) : .09f;
        estimate+=weight*(sample-estimate);
    }
    Decision decide(unsigned frame,unsigned limit,float metres,float radians,float focal,bool reset) {
        if(frame%30==1) refresh();
        auto now=Clock::now();
        float dt=fixedUs ? fixedUs*1.e-6f : std::clamp(std::chrono::duration<float>(now-last).count(),.001f,.1f);
        last=now;
        if(reset || frame==1) { metres=0; radians=0; bias=0; moving=false; prior=0; }
        Observation m{metres/dt,radians/dt,focal*(metres/10.f+radians)/dt,dt};
        unsigned cap=limit;
        const unsigned previous=prior;
        unsigned raw=0,limited=0,afterBand=0;
        float availableUs=0;
        if(options.targetUs) {
            float available=std::max(1.f,options.targetUs*options.headroom-15.f);
            cap=std::clamp(unsigned(available/estimate),1u,limit);
            availableUs=available;
            raw=unsigned(available/estimate);
            limited=afterBand=cap;
            if(prior) {
                if(cap>prior && cap<prior+prior/25) cap=prior;
                afterBand=cap;
                cap=std::min(cap,prior+std::max(1u,prior/8));
            }
        }
        prior=cap;
        const Strategy* strategy=&full;
        if(options.policy==Policy::MotionAdaptive) strategy=&adaptive;
        const float desired=strategy->desired(options,m,float(cap),moving);
        moving=desired>0;
        float tau=desired>bias?.012f:options.response;
        bias+=(desired-bias)*(-std::expm1(-dt/tau));
        if(bias<.01f || options.policy!=Policy::MotionAdaptive) bias=0;
        return {options.policy,options.targetUs,cap,estimate,bias,m,previous,raw,limited,afterBand,availableUs};
    }
};
}
