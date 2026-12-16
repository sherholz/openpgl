// Copyright 2020 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../data/Range.h"
#include "../data/SampleContainerInternal.h"
#include "../spatial/KNN.h"
#include "../spatial/Region.h"
#include "../spatial/kdtree/KDTree.h"
#include "FieldStatistics.h"

#ifdef USE_EMBREE_PARALLEL
#define TASKING_TBB
#include <embreeSrc/common/algorithms/parallel_for.h>
#else
#include <tbb/parallel_for.h>
#include <tbb/parallel_sort.h>
#endif
#define USE_PRECOMPUTED_NN 1

#define OPENPGL_MAX_KNN 4
#define OPENPGL_KNN_SIMD

namespace openpgl
{

template <int Vecsize, class TDirectionalDistributionFactory, template <typename, typename, typename> class TSpatialStructureBuilder>
struct Field
{
   public:
    using DirectionalDistributionFactory = TDirectionalDistributionFactory;
    using DirectionalDistributionFactorySettings = typename TDirectionalDistributionFactory::Configuration;
    using DirectionalDistribution = typename TDirectionalDistributionFactory::Distribution;

    using SampleContainer = SampleDataStorage::SampleContainer;
    using SampleContainerInternal = ContainerInternal<SampleData>;
    using ZeroValueSampleContainerInternal = ContainerInternal<ZeroValueSampleData>;

    typedef Region<DirectionalDistribution, typename TDirectionalDistributionFactory::Statistics> RegionType;
    typedef openpgl::Range RangeType;
    typedef std::pair<RegionType, RangeType> RegionStorageType;
    typedef tbb::concurrent_vector<RegionStorageType> RegionStorageContainerType;

    using SpatialStructureBuilder = TSpatialStructureBuilder<RegionType, SampleContainerInternal, ZeroValueSampleContainerInternal>;
    using SpatialStructure = typename SpatialStructureBuilder::SpatialStructure;
    using SpatialBuilderSettings = typename SpatialStructureBuilder::Settings;

    struct DebugSettings
    {
        bool fitRegions{true};
    };

    struct SpatialSettings
    {
        SpatialBuilderSettings spatialSubdivBuilderSettings;
        bool useStochasticNNLookUp{false};
        bool useISNNLookUp{false};
        bool deterministic{false};
#ifdef OPENPGL_VSP_GUIDING
        bool varianceBasedVSP{false};
#endif
        float decayOnSpatialSplit{0.25f};

        std::string toString() const;
    };

    struct Settings
    {
        SpatialSettings settings;
        DirectionalDistributionFactorySettings distributionFactorySettings;
        DebugSettings debugSettings;
        std::string toString() const;
    };

    struct NearestRegion{
        int id{0};
        float sqrDist{FLT_MAX};
    };

    struct KNNCandidates{
#ifdef OPENPGL_KNN_SIMD
        embree::vint4 ids;
        embree::vfloat4 sqrDists;
#else
        int ids[OPENPGL_MAX_KNN];
        float sqrDists[OPENPGL_MAX_KNN];
#endif
        int size{0};
        int maxIdx{0};
        float maxSprDist{FLT_MAX};
#ifdef OPENPGL_KNN_SIMD
        // write one lane by blending, without going through memory
        inline void setLane(const int lane, const int regionIdx, const float sqrDist){
            const embree::vboolf4 mask = embree::vint4(embree::step) == embree::vint4(lane);
            ids = select(mask, embree::vint4(regionIdx), ids);
            sqrDists = select(mask, embree::vfloat4(sqrDist), sqrDists);
        }
#endif
        inline void insert(const int regionIdx, const float sqrDist){
            if (size < OPENPGL_MAX_KNN) {
#ifdef OPENPGL_KNN_SIMD
                setLane(size, regionIdx, sqrDist);
#else
                ids[size] = regionIdx;
                sqrDists[size] = sqrDist;
#endif
                size++;
                if(size == OPENPGL_MAX_KNN) {
#ifdef OPENPGL_KNN_SIMD
                    const embree::vfloat4 vmax = embree::vreduce_max(sqrDists);                  // max broadcast to all 4 lanes
                    maxIdx= embree::bsf(embree::movemask(sqrDists == vmax));       // first lane equal to the max
                    maxSprDist = vmax[0];
#else
                    maxSprDist = sqrDists[0];
                    for(int i = 1;i < OPENPGL_MAX_KNN; i++) {
                        if(sqrDists[i] > maxSprDist) {
                            maxSprDist = sqrDists[i];
                            maxIdx = i;
                        }
                    }
#endif
                }
            } else if (sqrDist < maxSprDist){
#ifdef OPENPGL_KNN_SIMD
                setLane(maxIdx, regionIdx, sqrDist);
#else
                sqrDists[maxIdx] = sqrDist;
                ids[maxIdx] = regionIdx;
#endif
#ifdef OPENPGL_KNN_SIMD
                const embree::vfloat4 vmax = embree::vreduce_max(sqrDists);                  // max broadcast to all 4 lanes
                maxIdx= embree::bsf(embree::movemask(sqrDists == vmax));       // first lane equal to the max
                maxSprDist = vmax[0];
#else
                maxIdx = 0;
                maxSprDist = sqrDists[maxIdx];

                for (int i = 1; i < OPENPGL_MAX_KNN; i++) {
                    if (sqrDists[i] > maxSprDist) {
                        maxSprDist = sqrDists[i];
                        maxIdx = i;
                    } 
                }
#endif
            }
        }

        inline float worstSprDist() const { return maxSprDist;}

        inline int sampleIdBasedOnDistance(float *sample, float scale) {

            const float sigma = std::sqrt(maxSprDist) / 4.0f;
            embree::vfloat4 dist = embree::fastapprox::exp(-0.5f * sqrDists / (sigma * sigma));
            const embree::vfloat4 cdfs = vinclusive_prefix_sum(dist);
            const float sumDist = cdfs[3];
            const float searched = *sample * sumDist;
            const size_t idx = embree::select_min(cdfs >= searched, cdfs);
            const float sumCDF = idx > 0 ? cdfs[idx - 1] : 0.f;
            *sample = std::min(1 - FLT_EPSILON, (searched - sumCDF) / dist[idx]);
            return this->ids[idx];
        }
    };

   public:
    Field() = default;

    Field(const Field &) = delete;

    Field(const Settings &settings)
    {
        m_decayOnSpatialSplit = settings.settings.decayOnSpatialSplit;
        m_deterministic = settings.settings.deterministic;
        m_fitRegions = settings.debugSettings.fitRegions;
        m_useStochasticNNLookUp = settings.settings.useStochasticNNLookUp;
        m_useISNNLookUp = settings.settings.useISNNLookUp;
        m_spatialSubdivBuilderSettings = settings.settings.spatialSubdivBuilderSettings;
#ifdef OPENPGL_VSP_GUIDING
        m_vspVarianceBased = settings.settings.varianceBasedVSP;
#endif
        m_distributionFactorySettings = settings.distributionFactorySettings;
        samples_.reserve(1e6);
    }

    ~Field()
    {
        m_regionKNNSearchTree.reset();
    }

    void setSceneBounds(const openpgl::BBox &sceneBounds)
    {
        m_sceneBounds = sceneBounds;
        m_isSceneBoundsSet = true;
    }

    openpgl::BBox getSceneBounds() const
    {
        return m_sceneBounds;
    }

    void setIsSurface(const bool isSurface)
    {
        m_isSurface = isSurface;
    }

    inline const RegionType *getRegion(const openpgl::Point3 &p, openpgl::Vector3 sample, uint32_t &id) const
    {
        if (m_iteration > 0 && embree::inside(m_spatialSubdiv.getBounds(), p))
        {
            switch(m_lookup_type) {
                case PGL_LOOKUP_REGION:
                {
                    uint32_t dataIdx = m_spatialSubdiv.getDataIdxAtPos(p);
                    OPENPGL_ASSERT(dataIdx < m_regionStorageContainer.size());
                    id = dataIdx;
                    return &m_regionStorageContainer[dataIdx].first;
                }
                case PGL_LOOKUP_KNN_LIST: 
                {
                    uint32_t regionIdx = getApproximateClosestRegionIdx(m_regionKNNSearchTree, p, &sample.x, id);
                    return &m_regionStorageContainer[regionIdx].first;
                    break;
                }
                case PGL_LOOKUP_KNN:
                {
                    int containingRegionIdx;
                    int _visitedLeafs = 0;
                    KNNCandidates knnCandidates = getKNNRegionIndices(p, m_spatialSubdiv.m_nodesPtr, containingRegionIdx, _visitedLeafs);
                    int knnId = knnCandidates.ids[int(float(OPENPGL_MAX_KNN) * sample.x)];
                    return &m_regionStorageContainer[knnId].first;
                    break;
                }
                case PGL_LOOKUP_NN:
                {
                    NearestRegion nearestRegion = getNearestRegion(p, m_spatialSubdiv.m_nodesPtr);
                    return &m_regionStorageContainer[nearestRegion.id].first;
                    break;
                }
                case PGL_LOOKUP_FLANN:
                {
                    uint32_t regionIdx = getClosestRegionIdx(m_regionKNNSearchTree, p, &sample.x, id);
                    if (regionIdx != -1)
                    {
                        return &m_regionStorageContainer[regionIdx].first;
                    }
                    else
                    {
                        return nullptr;
                    }
                    break;
                }
                case PGL_LOOKUP_KNN_LIST_IS: 
                {
                    uint32_t regionIdx = m_spatialSubdiv.getDataIdxAtPos(p);
                    regionIdx = m_regionKNNSearchTree.sampleApproximateClosestRegionIdxIS(regionIdx, p, &sample.x);
                    return &m_regionStorageContainer[regionIdx].first;
                    break;
                }
                case PGL_LOOKUP_KNN_IS: 
                {
                    int containingRegionIdx;
                    int _visitedLeafs = 0;
                    KNNCandidates knnCandidates = getKNNRegionIndices(p, m_spatialSubdiv.m_nodesPtr, containingRegionIdx, _visitedLeafs);
                    int knnId = knnCandidates.sampleIdBasedOnDistance(&sample.x, m_lookup_scale);
                    return &m_regionStorageContainer[knnId].first;
                    break;
                }
                case PGL_LOOKUP_NN_IS: 
                {
                    NearestRegion nearestRegion = getNearestRegion(p, m_spatialSubdiv.m_nodesPtr);
                    Vector3 dir = squareToUniformSphere({sample.x, sample.y});
                    dir *= (sqrt(nearestRegion.sqrDist) * m_lookup_scale) * sample.z;
                    Point3 newP = p + dir;
                    newP.x = std::max(std::min(newP.x, m_sceneBounds.upper.x - FLT_EPSILON), m_sceneBounds.lower.x + FLT_EPSILON);
                    newP.y = std::max(std::min(newP.y, m_sceneBounds.upper.y - FLT_EPSILON), m_sceneBounds.lower.y + FLT_EPSILON);
                    newP.z = std::max(std::min(newP.z, m_sceneBounds.upper.z - FLT_EPSILON), m_sceneBounds.lower.z + FLT_EPSILON);
                    uint32_t regionIdx = m_spatialSubdiv.getDataIdxAtPos(newP);
                    return &m_regionStorageContainer[regionIdx].first;
                    break;
                }
                default:
                {
                    uint32_t dataIdx = m_spatialSubdiv.getDataIdxAtPos(p);
                    OPENPGL_ASSERT(dataIdx < m_regionStorageContainer.size());
                    id = dataIdx;
                    return &m_regionStorageContainer[dataIdx].first;
                    break;
                }
            }
        }
        else
        {
            return nullptr;
        }
    }

    void buildField(const SampleContainer &samples)
    {
        m_iteration = 0;
        m_totalSPP = 0;
        if (samples.samples.size() > 0)
        {
            Timer updateAll;
            Timer updateStep;

            if (samples_.capacity() < samples.samples.size())
            {
                samples_.reserve(2 * samples.samples.size());
            }
            samples_.resize(samples.samples.size());
#ifdef USE_EMBREE_PARALLEL
            embree::parallel_for(size_t(0), samples.samples.size(), size_t(4 * 4096), [&](const embree::range<size_t> &r) {
#else
            tbb::parallel_for(tbb::blocked_range<int>(0, samples.samples.size()), [&](tbb::blocked_range<int> r) {
#endif
                for (size_t i = r.begin(); i < r.end(); i++)
                    samples_[i] = samples.samples[i];
            });

            if (zeroValueSamples_.capacity() < samples.zeroValueSamples.size())
            {
                zeroValueSamples_.reserve(2 * samples.zeroValueSamples.size());
            }
            zeroValueSamples_.resize(samples.zeroValueSamples.size());
#ifdef USE_EMBREE_PARALLEL
            embree::parallel_for(size_t(0), samples.zeroValueSamples.size(), size_t(4 * 4096), [&](const embree::range<size_t> &r) {
#else
            tbb::parallel_for(tbb::blocked_range<int>(0, samples.zeroValueSamples.size()), [&](tbb::blocked_range<int> r) {
#endif
                for (size_t i = r.begin(); i < r.end(); i++)
                    zeroValueSamples_[i] = samples.zeroValueSamples[i];
            });
            m_timeLastUpdateCopySamples = updateStep.elapsed() * 1e-3f;

            if (!m_isSceneBoundsSet)
            {
                estimateSceneBounds(samples_);
            }
            updateStep.reset();
            buildSpatialStructure(m_sceneBounds, samples_);
            m_timeLastUpdateSpatialStructureUpdate = updateStep.elapsed() * 1e-3f;

            updateStep.reset();
            fitRegions(samples_, zeroValueSamples_);
            m_timeLastUpdateDirectionalDistributionUpdate = updateStep.elapsed() * 1e-3f;
            m_timeLastUpdate = updateAll.elapsed() * 1e-3f;
        }
        m_iteration++;
    }

    void updateField(const SampleContainer &samples)
    {
        if (samples.samples.size() > 0)
        {
            Timer updateAll;
            Timer updateStep;

            if (samples_.capacity() < samples.samples.size())
            {
                samples_.reserve(2 * samples.samples.size());
            }
            samples_.resize(samples.samples.size());
#ifdef USE_EMBREE_PARALLEL
            embree::parallel_for(size_t(0), samples.samples.size(), size_t(4 * 4096), [&](const embree::range<size_t> &r) {
#else
            tbb::parallel_for(tbb::blocked_range<int>(0, samples.samples.size()), [&](tbb::blocked_range<int> r) {
#endif
                for (size_t i = r.begin(); i < r.end(); i++)
                    samples_[i] = samples.samples[i];
            });

            if (zeroValueSamples_.capacity() < samples.zeroValueSamples.size())
            {
                zeroValueSamples_.reserve(2 * samples.zeroValueSamples.size());
            }
            zeroValueSamples_.resize(samples.zeroValueSamples.size());
#ifdef USE_EMBREE_PARALLEL
            embree::parallel_for(size_t(0), samples.zeroValueSamples.size(), size_t(4 * 4096), [&](const embree::range<size_t> &r) {
#else
            tbb::parallel_for(tbb::blocked_range<int>(0, samples.zeroValueSamples.size()), [&](tbb::blocked_range<int> r) {
#endif
                for (size_t i = r.begin(); i < r.end(); i++)
                    zeroValueSamples_[i] = samples.zeroValueSamples[i];
            });
            m_timeLastUpdateCopySamples = updateStep.elapsed() * 1e-3f;

            updateStep.reset();
            updateSpatialStructure(samples_, zeroValueSamples_);
            m_timeLastUpdateSpatialStructureUpdate = updateStep.elapsed() * 1e-3f;

            updateStep.reset();
            updateRegions(samples_, zeroValueSamples_);

            m_timeLastUpdateDirectionalDistributionUpdate = updateStep.elapsed() * 1e-3f;
            m_timeLastUpdate = updateAll.elapsed() * 1e-3f;
        }
        m_iteration++;
    }

    void resetField()
    {
        m_iteration = 0;
        m_totalSPP = 0;

        m_isSceneBoundsSet = false;
        m_sceneBounds = embree::empty;
        m_initialized = false;

        m_spatialSubdiv = SpatialStructure();
        m_regionStorageContainer.clear();
        m_regionKNNSearchTree.reset();
        m_regionKNNSearchTree.reset();
    }

    size_t getIteration() const
    {
        return m_iteration;
    }

    void serialize(std::ostream &os) const
    {
        os.write(reinterpret_cast<const char *>(&m_isSurface), sizeof(m_isSurface));
        os.write(reinterpret_cast<const char *>(&m_decayOnSpatialSplit), sizeof(m_decayOnSpatialSplit));
        os.write(reinterpret_cast<const char *>(&m_iteration), sizeof(m_iteration));
        os.write(reinterpret_cast<const char *>(&m_totalSPP), sizeof(m_totalSPP));
        os.write(reinterpret_cast<const char *>(&m_deterministic), sizeof(m_deterministic));
#ifdef OPENPGL_VSP_GUIDING
        os.write(reinterpret_cast<const char *>(&m_vspVarianceBased), sizeof(m_vspVarianceBased));
#endif
        os.write(reinterpret_cast<const char *>(&m_fitRegions), sizeof(m_fitRegions));
        os.write(reinterpret_cast<const char *>(&m_isSceneBoundsSet), sizeof(m_isSceneBoundsSet));
        os.write(reinterpret_cast<const char *>(&m_sceneBounds), sizeof(m_sceneBounds));
        os.write(reinterpret_cast<const char *>(&m_initialized), sizeof(m_initialized));

        os.write(reinterpret_cast<const char *>(&m_timeLastUpdate), sizeof(m_timeLastUpdate));
        os.write(reinterpret_cast<const char *>(&m_timeLastUpdateCopySamples), sizeof(m_timeLastUpdateCopySamples));
        os.write(reinterpret_cast<const char *>(&m_timeLastUpdateSpatialStructureUpdate), sizeof(m_timeLastUpdateSpatialStructureUpdate));
        os.write(reinterpret_cast<const char *>(&m_timeLastUpdateDirectionalDistributionUpdate), sizeof(m_timeLastUpdateDirectionalDistributionUpdate));

        m_distributionFactorySettings.serialize(os);
        m_spatialSubdivBuilderSettings.serialize(os);
        m_spatialSubdiv.serialize(os);
        size_t size = m_regionStorageContainer.size();
        os.write(reinterpret_cast<const char *>(&size), sizeof(size));
        for (size_t i = 0; i < size; i++)
        {
            m_regionStorageContainer[i].first.serialize(os);
            m_regionStorageContainer[i].second.serialize(os);
        }
        os.write(reinterpret_cast<const char *>(&m_useStochasticNNLookUp), sizeof(m_useStochasticNNLookUp));
        os.write(reinterpret_cast<const char *>(&m_useISNNLookUp), sizeof(m_useISNNLookUp));
        m_regionKNNSearchTree.serialize(os);
    }

    void deserialize(std::istream &is)
    {
        is.read(reinterpret_cast<char *>(&m_isSurface), sizeof(m_isSurface));
        is.read(reinterpret_cast<char *>(&m_decayOnSpatialSplit), sizeof(m_decayOnSpatialSplit));
        is.read(reinterpret_cast<char *>(&m_iteration), sizeof(m_iteration));
        is.read(reinterpret_cast<char *>(&m_totalSPP), sizeof(m_totalSPP));
        is.read(reinterpret_cast<char *>(&m_deterministic), sizeof(m_deterministic));
#ifdef OPENPGL_VSP_GUIDING
        is.read(reinterpret_cast<char *>(&m_vspVarianceBased), sizeof(m_vspVarianceBased));
#endif
        is.read(reinterpret_cast<char *>(&m_fitRegions), sizeof(m_fitRegions));
        is.read(reinterpret_cast<char *>(&m_isSceneBoundsSet), sizeof(m_isSceneBoundsSet));
        is.read(reinterpret_cast<char *>(&m_sceneBounds), sizeof(m_sceneBounds));
        is.read(reinterpret_cast<char *>(&m_initialized), sizeof(m_initialized));

        is.read(reinterpret_cast<char *>(&m_timeLastUpdate), sizeof(m_timeLastUpdate));
        is.read(reinterpret_cast<char *>(&m_timeLastUpdateCopySamples), sizeof(m_timeLastUpdateCopySamples));
        is.read(reinterpret_cast<char *>(&m_timeLastUpdateSpatialStructureUpdate), sizeof(m_timeLastUpdateSpatialStructureUpdate));
        is.read(reinterpret_cast<char *>(&m_timeLastUpdateDirectionalDistributionUpdate), sizeof(m_timeLastUpdateDirectionalDistributionUpdate));

        m_distributionFactorySettings.deserialize(is);
        m_spatialSubdivBuilderSettings.deserialize(is);
        m_spatialSubdiv.deserialize(is);
        size_t size;
        is.read(reinterpret_cast<char *>(&size), sizeof(size));
        m_regionStorageContainer.clear();
        m_regionStorageContainer.reserve(size);
        for (size_t i = 0; i < size; i++)
        {
            m_regionStorageContainer.emplace_back();
            m_regionStorageContainer[i].first.deserialize(is);
            m_regionStorageContainer[i].second.deserialize(is);
        }
        is.read(reinterpret_cast<char *>(&m_useStochasticNNLookUp), sizeof(m_useStochasticNNLookUp));
        is.read(reinterpret_cast<char *>(&m_useISNNLookUp), sizeof(m_useISNNLookUp));
        m_regionKNNSearchTree.deserialize(is);

        if (m_useStochasticNNLookUp && USE_PRECOMPUTED_NN && m_regionKNNSearchTree.isBuild())
        {
            m_regionKNNSearchTree.buildRegionNeighbours();
        }
        updateRegionPivotsAndBounds();
    }

    bool isValid() const
    {
        bool valid = true;
        size_t nGuidingRegions = m_regionStorageContainer.size();
        for (uint32_t n = 0; n < nGuidingRegions; n++)
        {
            valid = valid && m_regionStorageContainer[n].first.isValid() && m_regionStorageContainer[n].first.valid;
            valid = valid && m_regionStorageContainer[n].second.isValid();
        }
        return valid;
    }

    bool isInitialized() const
    {
        return m_initialized;
    }

   private:
    void estimateSceneBounds(const SampleContainerInternal &samples)
    {
        m_sceneBounds.lower = Vector3(std::numeric_limits<float>::max());
        m_sceneBounds.upper = Vector3(-std::numeric_limits<float>::max());
        m_isSceneBoundsSet = false;

        if (samples.size() > 0)
        {
            // TODO parallize this part (also use some stats?)
            for (const auto &sample : samples)
            {
                m_sceneBounds.extend(Vector3(sample.position.x, sample.position.y, sample.position.z));
            }
            Vector3 center = m_sceneBounds.center();
            m_sceneBounds.lower = center + 3.0f * (m_sceneBounds.lower - center);
            m_sceneBounds.upper = center + 3.0f * (m_sceneBounds.upper - center);
            m_isSceneBoundsSet = true;
        }
    }

    // Copies the region pivots into a compact array and computes, for every tree node,
    // the bounding box of the pivots of all regions below it. The KNN search uses these
    // boxes to cull subtrees. Must be called whenever the tree or the pivots change.
    void updateRegionPivotsAndBounds()
    {
        m_regionPivots.resize(m_regionStorageContainer.size());
        for (size_t i = 0; i < m_regionStorageContainer.size(); i++)
        {
            m_regionPivots[i] = m_regionStorageContainer[i].first.sampleStatistics.getMean();
        }

        m_regionPivotBounds.resize(m_spatialSubdiv.m_nodes.size());
        if (!m_spatialSubdiv.m_nodes.empty() && !m_regionPivots.empty())
        {
            computePivotBounds(0);
        }
    }

    BBox computePivotBounds(const uint32_t nodeIdx)
    {
        const KDNode &node = m_spatialSubdiv.m_nodes[nodeIdx];
        BBox bounds;
        if (node.isLeaf())
        {
            const Point3 &pivot = m_regionPivots[node.getDataIdx()];
            bounds = BBox(pivot, pivot);
        }
        else
        {
            const uint32_t leftIdx = node.getLeftChildIdx();
            bounds = computePivotBounds(leftIdx);
            bounds.extend(computePivotBounds(leftIdx + 1));
        }
        m_regionPivotBounds[nodeIdx] = bounds;
        return bounds;
    }

    // squared distance from pos to the box (0 if pos is inside)
    static inline float boxSqDist(const Vector3 &pos, const BBox &box)
    {
        const Vector3 d = embree::max(embree::max(box.lower - pos, pos - box.upper), Vector3(0.0f));
        return dot(d, d);
    }

    void bruteForceKNN(const Vector3 pos, const KDNode* nodes, int nNodes, int *closestNodes, float *closestNodeDistances) const
    {
        const int MAX_KNN_NUM = 4;
        
        int knnSize = 0;
        float maxSqDist = 0;
        int maxSqDistI = 0; 
        for (int n = 0; n < nNodes; n++){
            const KDNode node = nodes[n];
            if (node.isLeaf()){
                const int dataIdx = node.getDataIdx();
                const Vector3 diff = m_regionStorageContainer[dataIdx].first.distribution._pivotPosition - pos;
                const float sqDist = dot(diff, diff);
                if (knnSize < MAX_KNN_NUM) {
                    closestNodes[knnSize] = dataIdx;
                    closestNodeDistances[knnSize] = sqDist;
                    if (maxSqDist < sqDist) {
                        maxSqDist = sqDist;
                        maxSqDistI = knnSize;
                    }
                    knnSize++;
                } else {
                    if(sqDist < maxSqDist) {
                        // Replace the neighbour with the highest distance with the current one
                        // and find the new neighbour with the highest distance
                        closestNodes[maxSqDistI] = dataIdx;
                        closestNodeDistances[maxSqDistI] = sqDist;
                        maxSqDistI = 0;
                        maxSqDist = closestNodeDistances[maxSqDistI];
                        for (int i = 1; i < MAX_KNN_NUM; i++) {
                            if (closestNodeDistances[i] > maxSqDist) {
                                maxSqDist = closestNodeDistances[i];
                                maxSqDistI = i;
                            } 
                        }
                    }
                }
            }
        }
    }

KNNCandidates getKNNRegionIndices(const Vector3 pos, const KDNode* nodes, int &containingRegionIdx, int &visitedLeafs) const
    {
        KNNCandidates knnCandidates;
        containingRegionIdx = -1;
        visitedLeafs = 0;

        struct StackEntry {
            int nodeIdx;
            float minSqDist;   // lower bound on the squared distance from pos to this subtree
        };
        const uint STACK_SIZE = 32;
        StackEntry stack[STACK_SIZE];
        int stackSize = 1;
        stack[0] = {0, 0.0f};

        while (stackSize > 0) {
            const StackEntry entry = stack[--stackSize];

            // cull again with the current, possibly much smaller, maxSqDist
            if (entry.minSqDist >= knnCandidates.maxSprDist)
                continue;

            const KDNode node = nodes[entry.nodeIdx];

            // TODO store bounding boxes within tree for more precise culling
            if (node.isLeaf()) {
                visitedLeafs++;
                const int dataIdx = node.getDataIdx();
                if (containingRegionIdx < 0)
                    containingRegionIdx = dataIdx;   // first leaf = leaf containing pos

                const Vector3 diff = m_regionPivots[dataIdx] - pos;
                const float sqDist = dot(diff, diff);

                knnCandidates.insert(dataIdx, sqDist);
            } else {
                const uint8_t splitDim = node.getSplitDim();
                const float pivot = node.getSplitPivot();
                const float diff = pivot - pos[splitDim];
                const int first  = node.getLeftChildIdx() + (diff <= 0 ? 1 : 0);
                const int second = node.getLeftChildIdx() + (diff <= 0 ? 0 : 1);

                // far child: distance to the split plane, and never less than the parent's bound
                const float farSqDist = std::max(entry.minSqDist, diff * diff);

                OPENPGL_ASSERT(stackSize + 1 < STACK_SIZE);
                if (farSqDist < knnCandidates.maxSprDist) {
                    if (stackSize == STACK_SIZE) break;
                    stack[stackSize++] = {second, farSqDist};          // far child goes below
                }
                if (stackSize == STACK_SIZE) break;
                stack[stackSize++] = {first, entry.minSqDist};         // near child inherits the parent's bound
            }
        }
        return knnCandidates;
    }

    KNNCandidates getKNNRegionIndicesPivotBounds(const Vector3 pos, const KDNode* nodes, int &containingRegionIdx, int &visitedLeafs) const
    {
        KNNCandidates knnCandidates;
        containingRegionIdx = -1;
        visitedLeafs = 0;

        struct StackEntry {
            int nodeIdx;
            float minSqDist;   // squared distance from pos to the bounding box of the pivots below this node
            bool onPath;       // the node's cell contains pos: never culled, so the containing leaf is always found
        };
        const uint STACK_SIZE = 32;
        StackEntry stack[STACK_SIZE];
        int stackSize = 1;
        stack[0] = {0, 0.0f, true};

        while (stackSize > 0) {
            const StackEntry entry = stack[--stackSize];

            // cull again with the current, possibly much smaller, maxSqDist
            if (!entry.onPath && entry.minSqDist >= knnCandidates.maxSprDist)
                continue;

            const KDNode node = nodes[entry.nodeIdx];

            if (node.isLeaf()) {
                visitedLeafs++;
                const int dataIdx = node.getDataIdx();
                if (entry.onPath)
                    containingRegionIdx = dataIdx;

                const Vector3 diff = m_regionPivots[dataIdx] - pos;
                const float sqDist = dot(diff, diff);
                
                knnCandidates.insert(dataIdx, sqDist);

            } else {
                const uint8_t splitDim = node.getSplitDim();
                const float pivot = node.getSplitPivot();
                const float diff = pivot - pos[splitDim];
                const int first  = node.getLeftChildIdx() + (diff <= 0 ? 1 : 0);
                const int second = node.getLeftChildIdx() + (diff <= 0 ? 0 : 1);

                // lower bounds: distance from pos to the pivot box of each child
                const StackEntry nearEntry = {first, boxSqDist(pos, m_regionPivotBounds[first]), entry.onPath};
                const StackEntry farEntry = {second, boxSqDist(pos, m_regionPivotBounds[second]), false};
                const bool pushNear = nearEntry.onPath || nearEntry.minSqDist < knnCandidates.maxSprDist;
                const bool pushFar = farEntry.minSqDist < knnCandidates.maxSprDist;

                // push the child with the larger bound first, so the closer one is popped next
                OPENPGL_ASSERT(stackSize + 1 < STACK_SIZE);
                if (pushNear && pushFar) {
                    if (stackSize + 1 >= STACK_SIZE) break;
                    const bool nearFirst = nearEntry.minSqDist <= farEntry.minSqDist;
                    stack[stackSize++] = nearFirst ? farEntry : nearEntry;
                    stack[stackSize++] = nearFirst ? nearEntry : farEntry;
                } else if (pushNear || pushFar) {
                    if (stackSize >= STACK_SIZE) break;
                    stack[stackSize++] = pushNear ? nearEntry : farEntry;
                }
            }
        }
        return knnCandidates;
    }

    // Nearest region pivot (K = 1): returns its region index and squared distance.
    // Same traversal as getKNNRegionIndices, but the candidate list is one (index, distance)
    // pair, so culling starts as soon as the first leaf has been visited.
    NearestRegion getNearestRegion(const Vector3 pos, const KDNode *nodes) const
    {
        NearestRegion nearestRegion = {-1, FLT_MAX};

        struct StackEntry {
            int nodeIdx;
            float minSqDist;   // lower bound on the squared distance from pos to this subtree
        };
        const uint STACK_SIZE = 32;
        StackEntry stack[STACK_SIZE];
        int stackSize = 1;
        stack[0] = {0, 0.0f};

        while (stackSize > 0) {
            const StackEntry entry = stack[--stackSize];
            if (entry.minSqDist >= nearestRegion.sqrDist)
                continue;

            const KDNode node = nodes[entry.nodeIdx];
            if (node.isLeaf()) {
                const int dataIdx = node.getDataIdx();
                const Vector3 diff = m_regionPivots[dataIdx] - pos;
                const float sqDist = dot(diff, diff);
                if (sqDist < nearestRegion.sqrDist) {
                    nearestRegion.sqrDist = sqDist;
                    nearestRegion.id = dataIdx;
                }
            } else {
                const uint8_t splitDim = node.getSplitDim();
                const float diff = node.getSplitPivot() - pos[splitDim];
                const int first  = node.getLeftChildIdx() + (diff <= 0 ? 1 : 0);
                const int second = node.getLeftChildIdx() + (diff <= 0 ? 0 : 1);
                const float farSqDist = std::max(entry.minSqDist, diff * diff);

                OPENPGL_ASSERT(stackSize + 1 < STACK_SIZE);
                if (farSqDist < nearestRegion.sqrDist) {
                    if (stackSize == STACK_SIZE) break;
                    stack[stackSize++] = {second, farSqDist};      // far child goes below
                }
                if (stackSize == STACK_SIZE) break;
                stack[stackSize++] = {first, entry.minSqDist};     // near child on top
            }
        }
        return nearestRegion;
    }

    // Nearest region pivot (K = 1), culling by the bounding box of the pivots below each node.
    // Children are ordered by their box distance only, so the split is not needed.
    NearestRegion getNearestRegionPivotBounds(const Vector3 pos, const KDNode *nodes) const
    {
        NearestRegion nearestRegion = {-1, FLT_MAX};

        struct StackEntry {
            int nodeIdx;
            float minSqDist;   // squared distance from pos to the pivot box of this subtree
        };
        const uint STACK_SIZE = 32;
        StackEntry stack[STACK_SIZE];
        int stackSize = 1;
        stack[0] = {0, 0.0f};

        while (stackSize > 0) {
            const StackEntry entry = stack[--stackSize];
            if (entry.minSqDist >= nearestRegion.sqrDist)
                continue;

            const KDNode node = nodes[entry.nodeIdx];
            if (node.isLeaf()) {
                const int dataIdx = node.getDataIdx();
                const Vector3 diff = m_regionPivots[dataIdx] - pos;
                const float sqDist = dot(diff, diff);
                if (sqDist < nearestRegion.sqrDist) {
                    nearestRegion.sqrDist = sqDist;
                    nearestRegion.id = dataIdx;
                }
            } else {
                const int left = node.getLeftChildIdx();
                const StackEntry a = {left, boxSqDist(pos, m_regionPivotBounds[left])};
                const StackEntry b = {left + 1, boxSqDist(pos, m_regionPivotBounds[left + 1])};
                const bool pushA = a.minSqDist < nearestRegion.sqrDist;
                const bool pushB = b.minSqDist < nearestRegion.sqrDist;

                // push the child with the larger bound first, so the closer one is popped next
                OPENPGL_ASSERT(stackSize + 1 < STACK_SIZE);
                if (pushA && pushB) {
                    if (stackSize + 1 >= STACK_SIZE) break;
                    const bool aFirst = a.minSqDist <= b.minSqDist;
                    stack[stackSize++] = aFirst ? b : a;
                    stack[stackSize++] = aFirst ? a : b;
                } else if (pushA || pushB) {
                    if (stackSize >= STACK_SIZE) break;
                    stack[stackSize++] = pushA ? a : b;
                }
            }
        }
        return nearestRegion;
    }

    uint32_t getStochKNNRegionIdx(const Vector3 pos, const KDNode* nodes, float &sample) const
    {
#ifdef USE_TREELETS
        return 0;
#else
        const int MAX_KNN_NUM = 4;
        int closestNodes[MAX_KNN_NUM];
        float closestNodeDistances[MAX_KNN_NUM];
        int knnSize = 0;
        float maxSqDist = 1e80;
        
        const uint STACK_SIZE = 32;
        int stack[STACK_SIZE];
        int stackSize = 1;
        stack[0] = 0;
        while (stackSize > 0) {
            const int nodeIdx = stack[--stackSize];
            const KDNode node = nodes[nodeIdx];

            // TODO store bounding boxes within tree for more precise culling
            if (node.isLeaf()) {
                const int dataIdx = node.getDataIdx();
                const Vector3 diff = m_regionStorageContainer[dataIdx].first.distribution._pivotPosition - pos;
                const float sqDist = dot(diff, diff);

                if (knnSize < MAX_KNN_NUM) {
                    closestNodes[knnSize] = dataIdx;
                    closestNodeDistances[knnSize] = sqDist;
                    knnSize++;
                } else if (sqDist < maxSqDist) {
                    float maxSqDist1 = sqDist;
                    float maxSqDist2 = -1;
                    int maxI1 = MAX_KNN_NUM;
                    for (int i = 0; i < MAX_KNN_NUM; i++) {
                        if (closestNodeDistances[i] > maxSqDist1) {
                            maxSqDist2 = maxSqDist1;
                            maxSqDist1 = closestNodeDistances[i];
                            maxI1 = i;
                        } else if (closestNodeDistances[i] > maxSqDist2) {
                            maxSqDist2 = closestNodeDistances[i];
                        }
                    }
                    if (maxI1 < MAX_KNN_NUM) {
                        closestNodes[maxI1] = dataIdx;
                        closestNodeDistances[maxI1] = sqDist;
                    }
                    maxSqDist = maxSqDist2;
                }
            } else {
                const uint8_t splitDim = node.getSplitDim();
                const float pivot = node.getSplitPivot();
                const float diff = pivot - pos[splitDim];
                const int first  = node.getLeftChildIdx() + (diff < 0 ? 0 : 1);
                const int second = node.getLeftChildIdx() + (diff < 0 ? 1 : 0);
                
                stack[stackSize++] = first;
                if (diff * diff < maxSqDist) {
                    if (stackSize == STACK_SIZE) {
                        break; // abort, cannot continue further
                    }
                    stack[stackSize++] = second;
                }
            }
        }

        float idx;
        sample = std::modf(sample * knnSize, &idx);
        return closestNodes[std::min((int)idx, knnSize - 1)];
#endif
    }

    inline uint32_t getClosestRegionIdx(const KNearestRegionsSearchTree<Vecsize> &knnTree, const openpgl::Point3 &p, float *sample, uint32_t &id) const
    {
        OPENPGL_ASSERT(knnTree.isBuild());
        const uint32_t regionIdx = knnTree.sampleClosestRegionIdx(p, sample);
        id = regionIdx;
        return regionIdx;
    }

    inline uint32_t getApproximateClosestRegionIdx(const KNearestRegionsSearchTree<Vecsize> &knnTree, const openpgl::Point3 &p, float *sample, uint32_t &id) const
    {
        OPENPGL_ASSERT(knnTree.isBuildNeighbours());
        uint32_t dataIdx = m_spatialSubdiv.getDataIdxAtPos(p);
        OPENPGL_ASSERT(dataIdx < m_regionStorageContainer.size());
        id = dataIdx;
        if (m_useISNNLookUp)
            return knnTree.sampleApproximateClosestRegionIdxIS(dataIdx, p, sample);
        else
            return knnTree.sampleApproximateClosestRegionIdx(dataIdx, p, sample);
    }

    inline void buildSpatialStructure(const BBox &bounds, SampleContainerInternal &samples)
    {
        m_spatialSubdivBuilder.build(m_spatialSubdiv, bounds, samples, m_regionStorageContainer, m_spatialSubdivBuilderSettings);
        if (m_useStochasticNNLookUp)
        {
            m_regionKNNSearchTree.buildRegionSearchTree(m_regionStorageContainer);
            if (USE_PRECOMPUTED_NN)
            {
                m_regionKNNSearchTree.buildRegionNeighbours();
            }
        }
        updateRegionPivotsAndBounds();
    }

    inline void updateSpatialStructure(SampleContainerInternal &samples, ZeroValueSampleContainerInternal &zeroValueSamples)
    {
        m_spatialSubdivBuilder.updateTree(m_spatialSubdiv, samples, m_regionStorageContainer, m_spatialSubdivBuilderSettings);
        m_spatialSubdivBuilder.insertTree(m_spatialSubdiv, zeroValueSamples, m_regionStorageContainer);
        if (m_useStochasticNNLookUp)
        {
            m_regionKNNSearchTree.reset();
            m_regionKNNSearchTree.buildRegionSearchTree(m_regionStorageContainer);
            if (USE_PRECOMPUTED_NN)
            {
                m_regionKNNSearchTree.buildRegionNeighbours();
            }
        }
        updateRegionPivotsAndBounds();
    }

    inline void fitRegions(SampleContainerInternal &samples, [[maybe_unused]] ZeroValueSampleContainerInternal &zeroValueSamples)
    {
        size_t nGuidingRegions = m_regionStorageContainer.size();
#if defined(OPENPGL_SHOW_PRINT_OUTS)
        std::cout << "fitRegion: " << (m_isSurface ? "surface" : "volume") << "\tnGuidingRegions = " << nGuidingRegions << std::endl;
#endif

#ifdef USE_EMBREE_PARALLEL
        embree::parallel_for(0, (int)nGuidingRegions, 1, [&](const embree::range<unsigned> &r) {
            for (size_t n = r.begin(); n < r.end(); n++)
#else
        tbb::parallel_for(tbb::blocked_range<int>(0, nGuidingRegions), [&](tbb::blocked_range<int> r) {
            for (int n = r.begin(); n < r.end(); ++n)
#endif
            {
                RegionStorageType &regionStorage = m_regionStorageContainer[n];
                // TODO: replace with the region pivot for consistency
                openpgl::Point3 sampleMean = regionStorage.first.sampleStatistics.getMean();
                if (regionStorage.second.size() > 0)
                {
                    if (m_deterministic)
                    {
                        std::sort(samples.begin() + regionStorage.second.m_begin, samples.begin() + regionStorage.second.m_end, SampleDataLess);
                    }

                    if (m_fitRegions)
                    {
                        typename DirectionalDistributionFactory::FittingStatistics fittingStats;
                        m_distributionFactory.prepareSamples(samples.data() + regionStorage.second.m_begin, regionStorage.second.m_end - regionStorage.second.m_begin,
                                                             regionStorage.first.sampleStatistics, m_distributionFactorySettings);
                        m_distributionFactory.fit(regionStorage.first.distribution, regionStorage.first.trainingStatistics, samples.data() + regionStorage.second.m_begin,
                                                  regionStorage.second.m_end - regionStorage.second.m_begin, m_distributionFactorySettings, fittingStats);
#ifdef OPENPGL_RADIANCE_CACHES
                        m_distributionFactory.updateFluenceEstimate(regionStorage.first.distribution, samples.data() + regionStorage.second.m_begin,
                                                                    regionStorage.second.m_end - regionStorage.second.m_begin, regionStorage.first.numZeroValueSamples,
                                                                    regionStorage.first.sampleStatistics);
                        regionStorage.first.outRadianceHist.update(samples.data() + regionStorage.second.m_begin, regionStorage.second.m_end - regionStorage.second.m_begin,
                                                                   zeroValueSamples.data() + regionStorage.second.m_is_begin,
                                                                   regionStorage.second.m_is_end - regionStorage.second.m_is_begin);
#endif
#ifdef OPENPGL_VSP_GUIDING
                        m_distributionFactory.updateVolumeScatterProbability(
                            regionStorage.first.distribution, regionStorage.first.trainingStatistics, samples.data() + regionStorage.second.m_begin,
                            regionStorage.second.m_end - regionStorage.second.m_begin, zeroValueSamples.data() + regionStorage.second.m_is_begin,
                            regionStorage.second.m_is_end - regionStorage.second.m_is_begin, m_vspVarianceBased);
#endif
                        // TODO: we should move setting the pivot to the factory
                        regionStorage.first.distribution._pivotPosition = sampleMean;
                        regionStorage.first.valid = regionStorage.first.distribution.isValid();
#ifdef OPENPGL_DEBUG_MODE
                        if (!regionStorage.first.valid)
                            std::cout << "!!!! " << (m_isSurface ? "Surface" : "Volume") << " regionStorage.first.valid !!! " << regionStorage.first.distribution.toString()
                                      << std::endl;
#endif
                    }
                    regionStorage.first.numSplits = 0;
                    regionStorage.first.initialized = true;
                }
                else
                {
                    regionStorage.first.valid = true;
                    regionStorage.first.initialized = false;
                    regionStorage.first.numSplits = 0;
                }
                regionStorage.second.reset();
                OPENPGL_ASSERT(regionStorage.first.isValid());
            }
        });
        m_initialized = true;
        OPENPGL_ASSERT(this->isValid());
    }

    void updateRegions(SampleContainerInternal &samples, [[maybe_unused]] ZeroValueSampleContainerInternal &zeroValueSamples)
    {
        size_t nGuidingRegions = m_regionStorageContainer.size();
#if defined(OPENPGL_SHOW_PRINT_OUTS)
        std::cout << "updateRegion: " << (m_isSurface ? "surface" : "volume") << "\tnGuidingRegions = " << nGuidingRegions << std::endl;
#endif
#ifdef USE_EMBREE_PARALLEL
        embree::parallel_for(0, (int)nGuidingRegions, 1, [&](const embree::range<unsigned> &r) {
            for (size_t n = r.begin(); n < r.end(); n++)
#else
        tbb::parallel_for(tbb::blocked_range<int>(0, nGuidingRegions), [&](tbb::blocked_range<int> r) {
            for (int n = r.begin(); n < r.end(); ++n)
#endif
            {
                RegionStorageType &regionStorage = m_regionStorageContainer[n];
                if (regionStorage.first.numSplits > 0)
                {
                    const float splitDecay = powf(this->m_decayOnSpatialSplit, (float)regionStorage.first.numSplits);
                    regionStorage.first.distribution.decay(splitDecay);
                    regionStorage.first.trainingStatistics.decay(splitDecay);
#ifdef OPENPGL_RADIANCE_CACHES
                    regionStorage.first.outRadianceHist.decay(splitDecay);
#endif
                    regionStorage.first.numSplits = 0;
                }

                // TODO: replace with the region pivot for consistency
                openpgl::Point3 sampleMean = regionStorage.first.sampleStatistics.getMean();
                if (regionStorage.second.size() > 0)
                {
#ifdef OPENPGL_DEBUG_MODE
                    RegionType oldRegion = regionStorage.first;
#endif
                    if (m_deterministic)
                    {
                        std::sort(samples.begin() + regionStorage.second.m_begin, samples.begin() + regionStorage.second.m_end, SampleDataLess);
                    }

                    if (m_fitRegions)
                    {
                        // TODO: we should move applying the paralax comp to the Distribution to the factory
                        if (regionStorage.first.initialized && DirectionalDistribution::ParallaxCompensation == 1)
                        {
                            regionStorage.first.trainingStatistics.sufficientStatistics.applyParallaxShift(regionStorage.first.distribution,
                                                                                                           regionStorage.first.distribution._pivotPosition - sampleMean);
                            regionStorage.first.distribution.performRelativeParallaxShift(regionStorage.first.distribution._pivotPosition - sampleMean);
                            OPENPGL_ASSERT(regionStorage.first.distribution.isValid());
                            OPENPGL_ASSERT(regionStorage.first.trainingStatistics.sufficientStatistics.isValid());
                        }
                        typename DirectionalDistributionFactory::FittingStatistics fittingStats;
                        m_distributionFactory.prepareSamples(samples.data() + regionStorage.second.m_begin, regionStorage.second.m_end - regionStorage.second.m_begin,
                                                             regionStorage.first.sampleStatistics, m_distributionFactorySettings);
                        if (regionStorage.first.initialized)
                        {
                            m_distributionFactory.update(regionStorage.first.distribution, regionStorage.first.trainingStatistics, samples.data() + regionStorage.second.m_begin,
                                                         regionStorage.second.m_end - regionStorage.second.m_begin, m_distributionFactorySettings, fittingStats);
                        }
                        else
                        {
                            m_distributionFactory.fit(regionStorage.first.distribution, regionStorage.first.trainingStatistics, samples.data() + regionStorage.second.m_begin,
                                                      regionStorage.second.m_end - regionStorage.second.m_begin, m_distributionFactorySettings, fittingStats);
                            regionStorage.first.initialized = true;
                        }
#ifdef OPENPGL_RADIANCE_CACHES
                        m_distributionFactory.updateFluenceEstimate(regionStorage.first.distribution, samples.data() + regionStorage.second.m_begin,
                                                                    regionStorage.second.m_end - regionStorage.second.m_begin, regionStorage.first.numZeroValueSamples,
                                                                    regionStorage.first.sampleStatistics);
                        regionStorage.first.outRadianceHist.update(samples.data() + regionStorage.second.m_begin, regionStorage.second.m_end - regionStorage.second.m_begin,
                                                                   zeroValueSamples.data() + regionStorage.second.m_is_begin,
                                                                   regionStorage.second.m_is_end - regionStorage.second.m_is_begin);
#endif
#ifdef OPENPGL_VSP_GUIDING
                        m_distributionFactory.updateVolumeScatterProbability(
                            regionStorage.first.distribution, regionStorage.first.trainingStatistics, samples.data() + regionStorage.second.m_begin,
                            regionStorage.second.m_end - regionStorage.second.m_begin, zeroValueSamples.data() + regionStorage.second.m_is_begin,
                            regionStorage.second.m_is_end - regionStorage.second.m_is_begin, m_vspVarianceBased);
#endif
                        regionStorage.first.valid = regionStorage.first.isValid();
#ifdef OPENPGL_DEBUG_MODE
                        if (!regionStorage.first.valid)
                        {
                            std::cout << "!!!! " << (m_isSurface ? "Surface" : "Volume") << " regionStorage.first.valid !!! " << regionStorage.first.distribution.toString()
                                      << std::endl;
                            storeInvalidRegionData("regionBeforeUpdate_" + std::string((m_isSurface ? "surf" : "vol")) + "_itr" + std::to_string(this->m_iteration) + "_region" +
                                                       std::to_string(n) + ".dump",
                                                   oldRegion, dataPoints, m_distributionFactorySettings);
                        }
#endif
                    }
                }
                else
                {
                    RegionStorageType &regionStorage = m_regionStorageContainer[n];
                    if (regionStorage.first.numSplits > 0)
                    {
                        const float splitDecay = powf(this->m_decayOnSpatialSplit, (float)regionStorage.first.numSplits);
                        regionStorage.first.trainingStatistics.decay(splitDecay);
                        regionStorage.first.distribution.decay(splitDecay);
                        regionStorage.first.numSplits = 0;
                    }
                }
                regionStorage.second.reset();
                OPENPGL_ASSERT(regionStorage.first.isValid());
            }
        });
        OPENPGL_ASSERT(this->isValid());
    }

    static void storeInvalidRegionData(const std::string &fileName, const RegionType &regionBeforeUpdate, const std::vector<SampleData> &samples,
                                       const DirectionalDistributionFactorySettings &factorySettings)
    {
        std::filebuf fbDump;
        fbDump.open(fileName, std::ios::out);
        std::ostream dumpStream(&fbDump);

        factorySettings.serialize(dumpStream);

        size_t numSamples = samples.size();
        dumpStream.write(reinterpret_cast<const char *>(&numSamples), sizeof(size_t));
        for (size_t i = 0; i < numSamples; i++)
        {
            dumpStream.write(reinterpret_cast<const char *>(&samples[i]), sizeof(openpgl::SampleData));
        }

        regionBeforeUpdate.serialize(dumpStream);
        fbDump.close();
    }

   public:
    static void loadInvalidRegionData(const std::string &fileName, RegionType &regionBeforeUpdate, std::vector<SampleData> &samples,
                                      DirectionalDistributionFactorySettings &factorySettings)
    {
        std::filebuf fbDumpIn;
        fbDumpIn.open(fileName, std::ios::in);
        std::istream dumpIStream(&fbDumpIn);

        factorySettings.deserialize(dumpIStream);
        samples.clear();
        size_t numSamples;
        dumpIStream.read(reinterpret_cast<char *>(&numSamples), sizeof(size_t));
        for (size_t i = 0; i < numSamples; i++)
        {
            SampleData dsd;
            dumpIStream.read(reinterpret_cast<char *>(&dsd), sizeof(openpgl::SampleData));
            samples.push_back(dsd);
        }
        regionBeforeUpdate.deserialize(dumpIStream);
        fbDumpIn.close();
    }

    bool operator==(const Field &b) const
    {
        bool equal = true;
        if (!m_initialized && !b.m_initialized)
            return true;
        if (m_isSurface != b.m_isSurface || m_decayOnSpatialSplit != b.m_decayOnSpatialSplit || m_iteration != b.m_iteration || m_totalSPP != b.m_totalSPP ||
            /*m_numThreads != b.m_numThreads ||*/ m_deterministic != b.m_deterministic || m_fitRegions != b.m_fitRegions || m_isSceneBoundsSet != b.m_isSceneBoundsSet ||
            m_sceneBounds.lower.x != b.m_sceneBounds.lower.x || m_sceneBounds.lower.y != b.m_sceneBounds.lower.y || m_sceneBounds.lower.z != b.m_sceneBounds.lower.z ||
            m_sceneBounds.upper.x != b.m_sceneBounds.upper.x || m_sceneBounds.upper.y != b.m_sceneBounds.upper.y || m_sceneBounds.upper.z != b.m_sceneBounds.upper.z ||
            m_initialized != b.m_initialized || !m_distributionFactorySettings.operator==(b.m_distributionFactorySettings) ||
            !m_spatialSubdivBuilderSettings.operator==(b.m_spatialSubdivBuilderSettings) ||
            //! m_spatialSubdiv.operator==(b.m_spatialSubdiv) ||
            m_useStochasticNNLookUp != b.m_useStochasticNNLookUp)
        {
            equal = false;
        }

        std::vector<uint32_t> dataStorageIndicesA;
        std::vector<KDNode> treeNodesA;
        m_spatialSubdiv.rearrangeNodesForCompare(treeNodesA, dataStorageIndicesA);

        std::vector<uint32_t> dataStorageIndicesB;
        std::vector<KDNode> treeNodesB;
        b.m_spatialSubdiv.rearrangeNodesForCompare(treeNodesB, dataStorageIndicesB);

        if (dataStorageIndicesA.size() != dataStorageIndicesB.size() || treeNodesA.size() != treeNodesB.size() ||
            m_regionStorageContainer.size() != b.m_regionStorageContainer.size())
        {
            equal = false;
            return equal;
        }

        for (uint32_t n = 0; n < treeNodesA.size(); n++)
        {
            if (!treeNodesA[n].operator==(treeNodesB[n]))
            {
                equal = false;
            }
        }

        for (uint32_t n = 0; n < dataStorageIndicesA.size(); n++)
        {
            size_t idxA = dataStorageIndicesA[n];
            size_t idxB = dataStorageIndicesB[n];
            if (!m_regionStorageContainer[idxA].second.operator==(b.m_regionStorageContainer[idxB].second) ||
                !m_regionStorageContainer[idxA].first.operator==(b.m_regionStorageContainer[idxB].first))
            {
                equal = false;
            }
        }
        return equal;
    }

    FieldStatistics *getStatistics() const
    {
        FieldStatistics *stats = new FieldStatistics();
        stats->numCacheRegions = m_regionStorageContainer.size();
        stats->numCacheRegionsReserved = m_regionStorageContainer.capacity();
        stats->sizePerCacheRegions = sizeof(RegionStorageType);
        stats->sizeAllCacheRegionsUsed = sizeof(RegionStorageType) * m_regionStorageContainer.size();
        stats->sizeAllCacheRegionsReserved = sizeof(RegionStorageType) * m_regionStorageContainer.capacity();
        stats->timeLastUpdate = m_timeLastUpdate;
        stats->timeLastUpdateCopySamples = m_timeLastUpdateCopySamples;
        stats->timeLastUpdateSpatialStructureUpdate = m_timeLastUpdateSpatialStructureUpdate;
        stats->timeLastUpdateDirectionalDistributionUpdate = m_timeLastUpdateDirectionalDistributionUpdate;

        stats->spatialStructureStatistics = m_spatialSubdiv.getStatistics();

        stats->directionalDistributionStatistics.sizePerDistribution = sizeof(DirectionalDistribution);
        stats->directionalDistributionStatistics.minNumberOfComponents = 1e10f;
        stats->directionalDistributionStatistics.maxNumberOfComponents = 0.0f;
        stats->directionalDistributionStatistics.averageNumberOfComponents = 0.0f;
        stats->directionalDistributionStatistics.secondMomentNumberOfComponents = 0.0f;

        int numDistributions = m_regionStorageContainer.size();
        for (int i = 0; i < numDistributions; i++)
        {
            int numDistributionComponents = m_regionStorageContainer[i].first.distribution.getNumComponents();
            stats->directionalDistributionStatistics.minNumberOfComponents =
                std::min(stats->directionalDistributionStatistics.minNumberOfComponents, (float)numDistributionComponents);
            stats->directionalDistributionStatistics.maxNumberOfComponents =
                std::max(stats->directionalDistributionStatistics.maxNumberOfComponents, (float)numDistributionComponents);
            stats->directionalDistributionStatistics.averageNumberOfComponents += numDistributionComponents;
            stats->directionalDistributionStatistics.secondMomentNumberOfComponents += numDistributionComponents * numDistributionComponents;
        }
        stats->directionalDistributionStatistics.averageNumberOfComponents /= float(numDistributions);
        stats->directionalDistributionStatistics.secondMomentNumberOfComponents /= float(numDistributions);
        stats->directionalDistributionStatistics.secondMomentNumberOfComponents = std::sqrt(stats->directionalDistributionStatistics.secondMomentNumberOfComponents);
        return stats;
    }

    bool validateDistributionPivots() const 
    {
        // Checking if the distribution pivots and the region means are the same
        bool valid = true; 
        for (int i = 0; i < m_regionStorageContainer.size(); i++)
        {
            Vector3 distributionPivot = m_regionStorageContainer[i].first.distribution._pivotPosition;
            Vector3 regionMeanPosition = m_regionStorageContainer[i].first.sampleStatistics.getMean();
            if(distributionPivot != regionMeanPosition) {
                valid = false;
                std::cout << "distributionPivot: " << distributionPivot << "\t regionMeanPosition: " << regionMeanPosition << std::endl;
            }
        }
        m_spatialSubdiv.validateRegionPivots(m_regionStorageContainer);
        return valid;
    }

    void sortKNNIndices(int *knnIndices, float *sqrDistances) const 
    {
        int tmpId;
        float tmpDist;
        for (int i = 0; i < 4; i++)
        {
            for (int j = i+1; j < 4; j++)
            {
                if(knnIndices[j] < knnIndices[i])
                {
                    tmpId = knnIndices[i];
                    tmpDist = sqrDistances[i];
                    knnIndices[i] = knnIndices[j];
                    sqrDistances[i] =  sqrDistances[j];
                    knnIndices[j] = tmpId;
                    sqrDistances[j] = tmpDist;
                }
            }
        }
    }

    std::string knnToString(int *knnIndices, float *sqrDistances) const {
        std::stringstream ss;
        ss << "knnIds: ";
        for (int i = 0; i < 4; i++) 
        {
            ss << knnIndices[i];
            if (i < 3)
                ss << ", ";
        }

        ss << "\tsqrDists: ";
        for (int i = 0; i < 4; i++) 
        {
            ss << sqrDistances[i];
            if (i < 3)
                ss << ", ";
        }

        return ss.str();
    }

    bool knnSame(int *knnIndices, int *knnIndicesComp) const 
    {
        bool same = true;
        for (int i = 0; i < 4; i++)
        {
            if (knnIndices[i] != knnIndicesComp[i]) 
            {
                same = false;
            }
        }
        return same;
    }

    int getKNNCLosestRegionIdx(Point3 pos, float *sample) const 
    {
        int containingRegionIdx;
        int _visitedLeafs = 0;
        KNNCandidates knnCandidates = getKNNRegionIndices(pos, m_spatialSubdiv.m_nodesPtr, containingRegionIdx, _visitedLeafs);
        return knnCandidates.ids[int(float(OPENPGL_MAX_KNN) * *sample)];
    }

    int getKNNCLosestRegionIdxPivotBounds(Point3 pos, float *sample) const 
    {
        int containingRegionIdx;
        int _visitedLeafs = 0;
        KNNCandidates knnCandidates = getKNNRegionIndicesPivotBounds(pos, m_spatialSubdiv.m_nodesPtr, containingRegionIdx, _visitedLeafs);
        return knnCandidates.ids[int(float(OPENPGL_MAX_KNN) * *sample)];
    }

    bool testKnnLookup(Point3 pos, int *visitedLeafes) const
    {
        bool valid = true;

        int knnIds[4];
        float sqrDists[4];
        bruteForceKNN(pos, m_spatialSubdiv.m_nodesPtr, m_spatialSubdiv.m_nodes.size(),knnIds, sqrDists);
        int knnIds2[4];
        float sqrDists2[4];
        int containingRegionIdx;
        int _visitedLeafs = 0;
        KNNCandidates knnCandidates = getKNNRegionIndices(pos, m_spatialSubdiv.m_nodesPtr, containingRegionIdx, _visitedLeafs);
        for(int i = 0; i < 4; i++)
        {
            knnIds2[i] = knnCandidates.ids[i];
            sqrDists2[i] = knnCandidates.sqrDists[i];
        }
        *visitedLeafes = _visitedLeafs;
        sortKNNIndices(knnIds, sqrDists);
        sortKNNIndices(knnIds2, sqrDists2);

        valid = knnSame(knnIds, knnIds2);
        if(!valid)
        {
            std::cout << knnToString(knnIds, sqrDists) << std::endl;
            std::cout << knnToString(knnIds2, sqrDists2) << std::endl;
        }
        if (containingRegionIdx != (int)m_spatialSubdiv.getDataIdxAtPos(pos))
        {
            std::cout << "containing region mismatch: " << containingRegionIdx << " != " << m_spatialSubdiv.getDataIdxAtPos(pos) << std::endl;
            valid = false;
        }
        return valid;
    }

    int regionLookup(Point3 pos, PGL_LOOKUP_TYPE type) const
    {
        float sample = 0.5f;
        uint32_t id;
        switch(type){
            case PGL_LOOKUP_REGION: 
            {
                return m_spatialSubdiv.getDataIdxAtPos(pos);
                break;
            }
            case PGL_LOOKUP_KNN_LIST: 
            {
                return getApproximateClosestRegionIdx(m_regionKNNSearchTree, pos, &sample, id);
                break;
            }
            case PGL_LOOKUP_KNN:
            {
                int containingRegionIdx;
                int _visitedLeafs = 0;
                KNNCandidates knnCandidates = getKNNRegionIndices(pos, m_spatialSubdiv.m_nodesPtr, containingRegionIdx, _visitedLeafs);
                
                int idx = containingRegionIdx;
                if (sample > 0.5f){
                    idx = knnCandidates.ids[4.0f * (sample - 0.5f)];
                }
                return idx;
                break;
            }
            case PGL_LOOKUP_KNN_PIVOT_REGIONS:
            {
                return getKNNCLosestRegionIdxPivotBounds(pos, &sample);
                break;
            }
            case PGL_LOOKUP_FLANN:
            {
                return getClosestRegionIdx(m_regionKNNSearchTree, pos, &sample, id);
                break;
            }
            case PGL_LOOKUP_NN:
            {
                NearestRegion nearestRegion = getNearestRegion(pos, m_spatialSubdiv.m_nodesPtr);
                return nearestRegion.id;
                break;
            }
            case PGL_LOOKUP_NN_PIVOT_REGIONS:
            {
                NearestRegion nearestRegion = getNearestRegionPivotBounds(pos, m_spatialSubdiv.m_nodesPtr);
                return nearestRegion.id;
                break;
            }
            default:
            {
                break;
            }
        }
        return 0;
    }

    void setLookupType(PGL_LOOKUP_TYPE type, float scale) {
        m_lookup_type = type;
        m_lookup_scale = scale;
    }

   private:
    bool m_isSurface{true};

    float m_decayOnSpatialSplit{0.25f};

    size_t m_iteration{0};
    size_t m_totalSPP{0};

    // flag to deactivate the training of the directional distributions (i.e., for benchmarking the spatial structure build)
    bool m_fitRegions{true};
    // if the fitting process should be deterministic (i.e, samples are sorted before training)
    bool m_deterministic{false};

#ifdef OPENPGL_VSP_GUIDING
    bool m_vspVarianceBased{false};
#endif

    bool m_isSceneBoundsSet{false};
    BBox m_sceneBounds{embree::empty};

    bool m_initialized{false};

    DirectionalDistributionFactory m_distributionFactory;
    DirectionalDistributionFactorySettings m_distributionFactorySettings;
    /////////////////////////////////////////////////////////
    ///////// Spatial Structure        //////////////////////
    /////////////////////////////////////////////////////////

    SpatialStructureBuilder m_spatialSubdivBuilder;
    SpatialBuilderSettings m_spatialSubdivBuilderSettings;

    SpatialStructure m_spatialSubdiv;
    RegionStorageContainerType m_regionStorageContainer;

    bool m_useStochasticNNLookUp{false};
    bool m_useISNNLookUp{false};
    KNearestRegionsSearchTree<Vecsize> m_regionKNNSearchTree;

    // compact copy of the region pivots, indexed by region (data) index
    std::vector<Point3> m_regionPivots;
    // bounding box of the pivots of all regions below each tree node, indexed by node index
    std::vector<BBox> m_regionPivotBounds;

    SampleContainerInternal samples_;
    ZeroValueSampleContainerInternal zeroValueSamples_;

    float m_timeLastUpdate{0.f};
    float m_timeLastUpdateCopySamples{0.f};
    float m_timeLastUpdateSpatialStructureUpdate{0.f};
    float m_timeLastUpdateDirectionalDistributionUpdate{0.f};

    PGL_LOOKUP_TYPE m_lookup_type;
    float m_lookup_scale{1.0f};
};

}  // namespace openpgl
