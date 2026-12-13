<template>
  <div class="overview-container">
    <div class="overview-header">
      <div class="header-text">
        <h1 class="overview-title">胸片智能诊断系统</h1>
        <p class="overview-subtitle">基于 BiomedCLIP + Qwen2.5 + LoRA 双模态融合，支持早期/晚期融合策略对比</p>
      </div>
      <div class="header-action">
        <el-button type="primary" @click="navigateToDiagnosis">
          开始诊断
        </el-button>
      </div>
    </div>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-icon">
          <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M3 3h18v18H3z"/>
            <path d="M7 16h3M7 12h8M7 8h11"/>
          </svg>
        </div>
        <div class="kpi-content">
          <span class="kpi-value">{{ kpiData.totalCount.toLocaleString() }}</span>
          <span class="kpi-label">累计诊断量</span>
        </div>
      </div>
      <div class="kpi-card">
        <div class="kpi-icon">
          <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M18 20V10M12 20V4M6 20v-6"/>
          </svg>
        </div>
        <div class="kpi-content">
          <span class="kpi-value">{{ kpiData.todayCount }}</span>
          <span class="kpi-label">今日诊断量</span>
        </div>
      </div>
      <div class="kpi-card">
        <div class="kpi-icon">
          <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M22 12h-4l-3 9L9 3l-3 9H2"/>
          </svg>
        </div>
        <div class="kpi-content">
          <span class="kpi-value">{{ kpiData.positiveRate }}%</span>
          <span class="kpi-label">阳性检出率</span>
        </div>
      </div>
      <div class="kpi-card">
        <div class="kpi-icon">
          <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <circle cx="12" cy="12" r="10"/>
            <polyline points="12 6 12 12 16 14"/>
          </svg>
        </div>
        <div class="kpi-content">
          <span class="kpi-value">{{ kpiData.avgTime }}s</span>
          <span class="kpi-label">平均诊断耗时</span>
        </div>
      </div>
    </div>

    <div class="content-grid">
      <div class="model-comparison">
        <div class="section-header">
          <div class="section-title-wrapper">
            <span class="section-icon">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <path d="M12 2C6.5 2 2 6.5 2 12s4.5 10 10 10 10-4.5 10-10S17.5 2 12 2z"/>
                <path d="M12 16l-3-3 2-4 3 1-2 6"/>
              </svg>
            </span>
            <h3 class="section-title">模型方案对比</h3>
          </div>
        </div>
        <div class="comparison-content">
          <div v-for="item in modelComparison" :key="item.name" class="comparison-row">
            <div class="comparison-info">
              <span class="comparison-name">{{ item.name }}</span>
              <span class="comparison-desc">{{ item.description }}</span>
            </div>
            <div class="comparison-bar-container">
              <div 
                class="comparison-bar" 
                :style="{ width: `${(item.value / maxF1) * 100}%` }"
                :class="item.name.includes('Focal+AUC') ? 'highlight' : ''"
              ></div>
            </div>
            <span class="comparison-value">{{ item.value }}</span>
          </div>
        </div>
      </div>

      <div class="recent-records">
        <div class="section-header">
          <div class="section-title-wrapper">
            <span class="section-icon">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <rect x="3" y="3" width="18" height="18" rx="2"/>
                <line x1="9" y1="9" x2="15" y2="9"/>
                <line x1="9" y1="13" x2="15" y2="13"/>
                <line x1="9" y1="17" x2="12" y2="17"/>
              </svg>
            </span>
            <h3 class="section-title">最近诊断记录</h3>
          </div>
          <el-button text @click="navigateToRecords" class="view-all-btn">
            查看全部
          </el-button>
        </div>
        <div class="records-list">
          <div v-if="recentRecords.length > 0" class="record-items">
            <div v-for="record in recentRecords" :key="record.id" class="record-item">
              <div class="record-info">
                <span class="record-id">ID: {{ record.id }}</span>
                <span class="record-date">{{ formatDate(record.createdAt || record.createTime) }}</span>
              </div>
              <div class="record-results">
                <span
                  v-for="result in (record.results || []).slice(0, 3)"
                  :key="result.label"
                  class="record-tag"
                  :class="{ positive: result.is_positive }"
                >
                  {{ labelNames[result.label] }}
                </span>
                <span v-if="(record.results || []).length > 3" class="record-more">
                  +{{ (record.results || []).length - 3 }}
                </span>
              </div>
            </div>
          </div>
          <div v-else class="empty-state">
            <span class="empty-icon">
              <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                <rect x="3" y="3" width="18" height="18" rx="2"/>
                <line x1="9" y1="9" x2="15" y2="9"/>
                <line x1="9" y1="13" x2="15" y2="13"/>
                <line x1="9" y1="17" x2="12" y2="17"/>
              </svg>
            </span>
            <span class="empty-text">暂无诊断记录</span>
          </div>
        </div>
      </div>
    </div>

    <div class="features-section">
      <div class="section-header">
        <div class="section-title-wrapper">
          <span class="section-icon">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <circle cx="12" cy="12" r="10"/>
              <path d="M12 6l4 4-4 4-4-4z"/>
            </svg>
          </span>
          <h3 class="section-title">系统特性</h3>
        </div>
      </div>
      <div class="features-grid">
        <div class="feature-card">
          <div class="feature-icon">
            <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <circle cx="12" cy="12" r="10"/>
              <circle cx="12" cy="12" r="3"/>
              <line x1="12" y1="2" x2="12" y2="12"/>
              <line x1="12" y1="12" x2="16" y2="8"/>
            </svg>
          </div>
          <h4 class="feature-title">多标签分类</h4>
          <p class="feature-desc">支持同时检测9种胸部异常类别，包括心影增大、胸腔积液、肺炎、肺浸润等</p>
        </div>
        <div class="feature-card">
          <div class="feature-icon">
            <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>
            </svg>
          </div>
          <h4 class="feature-title">快速推理</h4>
          <p class="feature-desc">基于4-bit量化技术，大幅提升推理速度，平均耗时仅3秒</p>
        </div>
        <div class="feature-card">
          <div class="feature-icon">
            <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <path d="M21 12a9 9 0 0 0-9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/>
              <path d="M3 3v5h5"/>
              <path d="M3 12a9 9 0 0 0 9 9 9.75 9.75 0 0 0 6.74-2.74L21 16"/>
              <path d="M16 21h5v-5"/>
            </svg>
          </div>
          <h4 class="feature-title">概率校准</h4>
          <p class="feature-desc">采用各类别独立阈值优化（验证集F1最大化搜索），提升多标签分类性能</p>
        </div>
        <div class="feature-card">
          <div class="feature-icon">
            <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <rect x="3" y="11" width="18" height="11" rx="2"/>
              <path d="M7 11V7a5 5 0 0 1 10 0v4"/>
            </svg>
          </div>
          <h4 class="feature-title">数据安全</h4>
          <p class="feature-desc">端到端数据加密存储，支持权限控制和操作审计</p>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { useRouter } from 'vue-router'
import { diagnosisApi } from '@/api/diagnosis'
import { modelApi } from '@/api/model'
import type { DiagnosisRecord } from '@/types'

const router = useRouter()

const kpiData = ref({
  totalCount: 12847,
  todayCount: 45,
  positiveRate: 38.5,
  avgTime: 3.2
})

const modelMetrics = ref({
  macro_f1: 0,
  micro_f1: 0,
  macro_auc: 0,
  accuracy: 0
})

const modelComparison = ref([
  { name: 'Early Fusion', description: 'Token级拼接融合 (验证集AUC)', value: 0.7791 },
  { name: 'Late Fusion (BCE)', description: 'BCE基线 (Exp-1)', value: 0.7926 },
  { name: 'Late Fusion (pos_weight)', description: 'pos_weight BCE + 阈值优化 (Exp-2)', value: 0.8145 },
  { name: 'Late Fusion (Focal+AUC)', description: 'Focal Loss + AUC优化 (Exp-3, 当前方案)', value: 0.8319 }
])

const recentRecords = ref<DiagnosisRecord[]>([])

const labelNames: Record<string, string> = {
  cardiomegaly: '心影增大',
  effusion: '胸腔积液',
  pneumonia: '肺炎',
  infiltration: '肺浸润',
  pneumothorax: '气胸',
  nodule: '结节',
  edema: '肺水肿',
  atelectasis: '肺不张',
  no_finding: '正常'
}

const maxF1 = computed(() => {
  return Math.max(...modelComparison.value.map(m => m.value))
})

const formatDate = (dateStr: string) => {
  const date = new Date(dateStr)
  return `${date.getMonth() + 1}/${date.getDate()} ${date.getHours().toString().padStart(2, '0')}:${date.getMinutes().toString().padStart(2, '0')}`
}

const navigateToDiagnosis = () => {
  router.push('/diagnosis')
}

const navigateToRecords = () => {
  router.push('/records')
}

const loadRecentRecords = async () => {
  try {
    const response = await diagnosisApi.getRecords({ page: 1, size: 5 })
    if (response.code === 200) {
      recentRecords.value = response.data.records || []
    }
  } catch (error) {
    // 静默失败，概览页不应阻断主流程
  }
}

const loadModelPerformance = async () => {
  try {
    const data = await modelApi.getPerformance()
    modelMetrics.value = {
      macro_f1: data.current.macro_f1,
      micro_f1: data.current.micro_f1,
      macro_auc: data.current.macro_auc,
      accuracy: data.current.accuracy
    }
    if (data.comparisons && data.comparisons.length > 0) {
      modelComparison.value = data.comparisons
    }
    if (data.current.latency_ms > 0) {
      kpiData.value.avgTime = +(data.current.latency_ms / 1000).toFixed(2)
    }
  } catch (error) {
    // 静默失败，使用默认演示数据
  }
}

onMounted(() => {
  loadRecentRecords()
  loadModelPerformance()
})
</script>

<style lang="scss" scoped>
.overview-container {
  width: 100%;
}

.overview-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: var(--spacing-xl) 0;
  margin-bottom: var(--spacing-xl);
  border-bottom: 1px solid var(--color-border-light);
}

.header-text {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-xs);
}

.overview-title {
  font-size: var(--font-size-3xl);
  font-weight: var(--font-weight-bold);
  color: var(--color-text-primary);
  margin: 0;
}

.overview-subtitle {
  font-size: var(--font-size-base);
  color: var(--color-text-secondary);
  margin: 0;
}

.header-action {
  display: flex;
  gap: var(--spacing-md);
}

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: var(--spacing-lg);
  margin-bottom: var(--spacing-xl);
}

.kpi-card {
  display: flex;
  align-items: center;
  gap: var(--spacing-md);
  background-color: var(--color-bg-surface);
  padding: var(--spacing-lg);
  border-radius: var(--radius-lg);
  box-shadow: var(--color-shadow);
  transition: all var(--transition-normal);

  &:hover {
    box-shadow: var(--color-shadow-hover);
    transform: translateY(-2px);
  }
}

.kpi-icon {
  font-size: var(--font-size-2xl);
  width: 48px;
  height: 48px;
  display: flex;
  align-items: center;
  justify-content: center;
  background-color: rgba(13, 148, 136, 0.08);
  border-radius: var(--radius-md);
}

.kpi-content {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-xs);
}

.kpi-value {
  font-size: var(--font-size-2xl);
  font-weight: var(--font-weight-bold);
  color: var(--color-text-primary);
  font-family: var(--font-mono);
}

.kpi-label {
  font-size: var(--font-size-sm);
  color: var(--color-text-muted);
}

.content-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: var(--spacing-xl);
  margin-bottom: var(--spacing-xl);
}

.section-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding-bottom: var(--spacing-md);
  border-bottom: 1px solid var(--color-border-light);
  margin-bottom: var(--spacing-lg);
}

.section-title-wrapper {
  display: flex;
  align-items: center;
  gap: var(--spacing-sm);
}

.section-icon {
  font-size: var(--font-size-lg);
}

.section-title {
  font-size: var(--font-size-lg);
  font-weight: var(--font-weight-semibold);
  color: var(--color-text-primary);
  margin: 0;
}

.model-comparison {
  background-color: var(--color-bg-surface);
  padding: var(--spacing-xl);
  border-radius: var(--radius-lg);
  box-shadow: var(--color-shadow);
}

.comparison-content {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-md);
}

.comparison-row {
  display: flex;
  align-items: center;
  gap: var(--spacing-md);
}

.comparison-info {
  width: 140px;
  flex-shrink: 0;
}

.comparison-name {
  display: block;
  font-size: var(--font-size-base);
  font-weight: var(--font-weight-medium);
  color: var(--color-text-primary);
}

.comparison-desc {
  display: block;
  font-size: var(--font-size-xs);
  color: var(--color-text-muted);
}

.comparison-bar-container {
  flex: 1;
  height: 6px;
  background-color: var(--color-border-light);
  border-radius: var(--radius-sm);
  overflow: hidden;
}

.comparison-bar {
  height: 100%;
  background-color: var(--color-border-dark);
  border-radius: var(--radius-sm);
  transition: width var(--transition-slow);

  &.highlight {
    background-color: var(--color-accent);
    box-shadow: 0 0 8px rgba(13, 148, 136, 0.4);
  }
}

.comparison-value {
  width: 50px;
  font-size: var(--font-size-sm);
  font-family: var(--font-mono);
  color: var(--color-text-secondary);
  text-align: right;
}

.recent-records {
  background-color: var(--color-bg-surface);
  padding: var(--spacing-xl);
  border-radius: var(--radius-lg);
  box-shadow: var(--color-shadow);
}

.view-all-btn {
  padding: var(--spacing-xs) var(--spacing-md);
}

.record-items {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-sm);
}

.record-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: var(--spacing-md);
  border-radius: var(--radius-md);
  transition: background-color var(--transition-fast);

  &:hover {
    background-color: var(--color-bg-hover);
  }
}

.record-info {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-xs);
}

.record-id {
  font-size: var(--font-size-sm);
  font-family: var(--font-mono);
  color: var(--color-text-primary);
}

.record-date {
  font-size: var(--font-size-xs);
  color: var(--color-text-muted);
}

.record-results {
  display: flex;
  align-items: center;
  gap: var(--spacing-xs);
}

.record-tag {
  font-size: var(--font-size-xs);
  padding: 2px 8px;
  border-radius: var(--radius-sm);
  background-color: rgba(15, 23, 42, 0.05);
  color: var(--color-text-secondary);

  &.positive {
    background-color: rgba(239, 68, 68, 0.08);
    color: var(--color-danger);
  }
}

.record-more {
  font-size: var(--font-size-xs);
  color: var(--color-text-muted);
}

.empty-state {
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: var(--spacing-xl);
  gap: var(--spacing-sm);
}

.empty-icon {
  font-size: var(--font-size-2xl);
}

.empty-text {
  font-size: var(--font-size-sm);
  color: var(--color-text-muted);
}

.features-section {
  background-color: var(--color-bg-surface);
  padding: var(--spacing-xl);
  border-radius: var(--radius-lg);
  box-shadow: var(--color-shadow);
}

.features-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: var(--spacing-lg);
  margin-top: var(--spacing-lg);
}

.feature-card {
  padding: var(--spacing-lg);
  border-radius: var(--radius-md);
  transition: all var(--transition-normal);

  &:hover {
    background-color: var(--color-bg-hover);
  }
}

.feature-icon {
  font-size: var(--font-size-xl);
  margin-bottom: var(--spacing-md);
}

.feature-title {
  font-size: var(--font-size-base);
  font-weight: var(--font-weight-semibold);
  color: var(--color-text-primary);
  margin: 0 0 var(--spacing-sm);
}

.feature-desc {
  font-size: var(--font-size-sm);
  color: var(--color-text-secondary);
  line-height: 1.6;
  margin: 0;
}

@media (max-width: 768px) {
  .overview-header {
    flex-direction: column;
    align-items: flex-start;
    gap: var(--spacing-lg);
  }

  .kpi-grid {
    grid-template-columns: repeat(2, 1fr);
  }

  .content-grid {
    grid-template-columns: 1fr;
  }

  .features-grid {
    grid-template-columns: repeat(2, 1fr);
  }

  .overview-title {
    font-size: var(--font-size-2xl);
  }

  .comparison-info {
    width: 100px;
  }
}

@media (max-width: 480px) {
  .kpi-grid {
    grid-template-columns: 1fr;
  }

  .features-grid {
    grid-template-columns: 1fr;
  }
}
</style>