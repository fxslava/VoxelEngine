#pragma once
// Included after MaterialFrontier in frontier.h. The production policy
// remains the default. Neither experiment predicts camera motion.
namespace wave6 {
template<class Cache>
void MaterialFrontier::pyramids(const Settings& s,const MaterialCamera& eye,Cache& cache,
                                uint64_t epoch,U limit,std::vector<Key>& need) {
    const int root=rootLod(s);
    const U capacity=cache.capacity();
    std::vector<U> directIds,guaranteed;
    directIds.reserve(entries.size());
    for(U i=0;i<entries.size();++i) {
        if(entries[i].exact) directIds.push_back(i);
        if(entries[i].guaranteed) guaranteed.push_back(i);
    }
    exact=U(directIds.size());
    auto overdue=[&](const Request& r) {
        return r.first && eye.feedbackFrame-r.first>=16;
    };
    auto byPriority=[&](U i,U j) {
        const auto& a=entries[i];
        const auto& b=entries[j];
        const bool oldA=overdue(a),oldB=overdue(b);
        if(oldA!=oldB) return oldA;
        if(oldA && a.first!=b.first) return a.first<b.first;
        if(a.distSq!=b.distSq) return a.distSq<b.distSq;
        return a.key<b.key;
    };
    std::sort(directIds.begin(),directIds.end(),byPriority);
    std::sort(guaranteed.begin(),guaranteed.end(),byPriority);

    // Every key is expanded once. Traverse visible requests in priority
    // order, so the first claimant of a shared dependency wins. Entries
    // and the dedup table can grow during descent. Keep indices, not refs.
    std::vector<unsigned char> visited(entries.size(),0);
    std::vector<U> prefix;
    std::vector<Request> missing;
    missing.reserve(entries.size());
    U funded=0;
    auto visit=[&](auto&& self,U i,float distance)->void {
        if(i>=visited.size()) visited.resize(entries.size(),0);
        if(visited[i]) return;
        visited[i]=1;
        const Key key=entries[i].key;
        if(key.lod<root) coverTaps(key,key.lod+1,[&](Key parent){
            U p=note(parent,distance,parent.lod==root,false);
            self(self,p,distance);
        });
        prefix.push_back(i);
    };
    auto remember=[&](Request r) {
        if(!eye.feedbackFrame || !limit) return;
        if(!r.first) r.first=eye.feedbackFrame;
        r.last=eye.feedbackFrame;
        if(deferred.size()<capacity) deferred.push_back(r);
    };
    // Preserve request ages for up to one jitter cycle across intermittent
    // absences. Use bounded history, with current requests taking precedence.
    std::vector<Request> absent;
    absent.swap(deferred);
    deferred.reserve(std::min<size_t>(capacity,entries.size()));
    auto admit=[&](U id) {
        const float distance=entries[id].distSq;
        prefix.clear();
        visit(visit,id,distance);
        // Even an interrupted chain is a valid prefix. The atlas consumes
        // this exact order, ending the batch if a reservation fails.
        if(prefix.size()>1) std::sort(prefix.begin(),prefix.end(),[&](U i,U j) {
            return entries[i].key.lod>entries[j].key.lod;
        });
        for(U i:prefix) {
            const Request r=entries[i];
            roots+=r.guaranteed;
            if(funded>=capacity) {
                ++unfunded;
                if(r.exact) remember(r);
                continue;
            }
            ++funded;
            if(cache.touch(r.key,epoch,r.exact)) {
                exactHits+=r.exact;
                continue;
            }
            if(need.size()<limit) need.push_back(r.key);
            else if(r.exact) remember(r);
            missing.push_back(r);
        }
    };
    // First protect ready root coverage and dedicate up to half (hybrid:
    // three quarters) of this frame to currently missing fallback. There is
    // no global wait for all roots before a nearby chain can complete.
    const U quota=eye.scheduler==2 ? limit-limit/4 : limit-limit/2;
    const bool aging=!directIds.empty() && overdue(entries[directIds.front()]);
    // When the pool itself is overcommitted, pinning every existing root
    // before overdue work could permanently exclude an older missing root.
    if(!aging) for(U i:guaranteed)
        if(need.size()<quota || cache.ready(entries[i].key)) admit(i);

    // A hybrid pass spends up to a quarter of the remaining budget bringing
    // more visible footprints within two levels of their requested level.
    // The proximity pass then finishes complete nearby pyramids first.
    if(eye.scheduler==2 && need.size()<limit) {
        const size_t target=need.size()+(limit-need.size())/4;
        for(U i:directIds) {
            if(need.size()>=target || funded==capacity || overdue(entries[i])) break;
            const auto r=entries[i];
            if(r.key.lod+2>=root) continue;
            coverTaps(r.key,r.key.lod+2,[&](Key parent){
                if(need.size()<target) admit(note(parent,r.distSq,false,false));
            });
        }
    }
    for(U i:directIds) admit(i);
    for(U i:guaranteed) admit(i);
    total=U(entries.size());
    // Retained requests never displace current work or trigger eviction.
    // Any newly introduced support counts against the same spare grants.
    const U spare=std::min(limit,capacity-cache.size());
    if(!absent.empty()) {
        auto compare=[](const Request& a,const Request& b) {
            if(a.first!=b.first) return a.first<b.first;
            if(a.distSq!=b.distSq) return a.distSq<b.distSq;
            return a.key<b.key;
        };
        if(need.size()<spare) std::sort(absent.begin(),absent.end(),compare);
        for(const auto& r:absent) {
            bool served=false;
            if(need.size()<spare && funded<capacity) {
                prefix.clear();
                visit(visit,note(r.key,r.distSq,false,false),r.distSq);
                if(prefix.size()>1) std::sort(prefix.begin(),prefix.end(),[&](U i,U j) {
                    return entries[i].key.lod>entries[j].key.lod;
                });
                for(U i:prefix) {
                    const Key k=entries[i].key;
                    if(need.size()==spare || funded==capacity) break;
                    ++funded;
                    if(!cache.touch(k,epoch,false)) {need.push_back(k);++retained;}
                    served|=(k==r.key);
                }
            }
            if(!served && deferred.size()<capacity && !cache.ready(r.key)) deferred.push_back(r);
        }
    }
    if(need.size()>capacity-cache.size()) cache.pressure(epoch,U(need.size()),true);
    // Keep storage for the next feedback cycle even when nearly warm.
    entries.resize(missing.size());
    std::copy(missing.begin(),missing.end(),entries.begin());
}

// Optional post-publication diagnostic, also valid for the control. Memoize
// by physical slot for this snapshot only. Bit 0 marks a new publication,
// 1 a visited slot, 2 a complete chain, 3 a chain completed by the batch
// and 4 a direct key already counted.
template<class Cache>
void MaterialFrontier::measureChains(const std::vector<Key>& demand,const Settings& s,
                                    const Cache& cache,const std::vector<Job>& jobs) {
    completeChains=readyChains=0;
    chainState.assign(cache.size(),0);
    for(const auto& job:jobs) chainState[job.slot]=1;
    const int root=rootLod(s);
    auto inspect=[&](auto&& self,Key k,U slot)->unsigned {
        if(slot==~0u) return 0;
        auto& state=chainState[slot];
        if(state&2) return state;
        bool complete=true,changed=(state&1)!=0;
        if(k.lod<root) coverTaps(k,k.lod+1,[&](Key p){
            if(!complete) return;
            unsigned parent=self(self,p,cache.slotOf(p));
            complete=(parent&4)!=0;
            changed|=(parent&8)!=0;
        });
        state|=2|(complete ? 4 : 0)|(complete && changed ? 8 : 0);
        return state;
    };
    for(auto k:demand) {
        const U slot=cache.slotOf(k);
        if(slot==~0u || (chainState[slot]&16)) continue;
        const unsigned status=inspect(inspect,k,slot);
        readyChains+=(status&4)!=0;
        completeChains+=(status&8)!=0;
        chainState[slot]|=16;
    }
}
}
