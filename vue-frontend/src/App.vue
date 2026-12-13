<template>
  <div class="app-container">
    <header class="app-header">
      <div class="header-content">
        <div class="header-brand" @click="activeTab = 'overview'">
          <div class="brand-icon">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <rect x="2" y="3" width="20" height="18" rx="2"/>
              <path d="M6 8h12M6 12h12M6 16h8"/>
            </svg>
          </div>
          <div class="brand-text">
            <span class="brand-title">胸片智能诊断</span>
            <span class="brand-subtitle">CXR Diagnosis System</span>
          </div>
        </div>
        <nav class="header-nav">
          <button
            v-for="tab in navTabs"
            :key="tab.name"
            class="nav-item"
            :class="{ active: activeTab === tab.name }"
            @click="activeTab = tab.name"
          >
            {{ tab.label }}
            <span v-if="activeTab === tab.name" class="nav-indicator"></span>
          </button>
        </nav>
      </div>
    </header>

    <main class="app-main">
      <div class="main-content">
        <div v-if="activeTab === 'overview'" class="page-content">
          <Overview />
        </div>

        <div v-else-if="activeTab === 'diagnosis'" class="page-content">
          <div class="diagnosis-layout">
            <div class="upload-section">
              <div class="section-header">
                <div class="section-title-wrapper">
                  <span class="section-icon">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
                      <polyline points="17 8 12 3 7 8"/>
                      <line x1="12" y1="3" x2="12" y2="15"/>
                    </svg>
                  </span>
                  <h3 class="section-title">胸片上传</h3>
                </div>
              </div>
              <div class="upload-area">
                <ImageUploader @file-change="handleFileChange" />
              </div>
              <div v-if="currentFile" class="action-area">
                <div class="options-area">
                  <label class="option-item">
                    <input type="checkbox" v-model="generateHeatmap" class="option-checkbox" />
                    <span class="option-label">生成热力图（Grad-CAM）</span>
                  </label>
                </div>
                <el-button type="primary" :loading="loading" @click="predict" :disabled="!currentFile || isPredicting">
                  {{ loading ? '诊断中...' : '开始诊断' }}
                </el-button>
              </div>
            </div>

            <div class="result-section">
              <div class="section-header">
                <div class="section-title-wrapper">
                  <span class="section-icon">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                      <rect x="3" y="3" width="18" height="18" rx="2"/>
                      <line x1="9" y1="18" x2="9" y2="6"/>
                      <line x1="15" y1="18" x2="15" y2="10"/>
                    </svg>
                  </span>
                  <h3 class="section-title">多标签分类结果</h3>
                </div>
                <span v-if="results?.length" class="result-count">
                  高风险 {{ results.filter(r => r.risk_level === 'high_risk').length }} 项 · 疑似 {{ results.filter(r => r.risk_level === 'suspected').length }} 项
                </span>
              </div>

              <div v-if="imageQuality && !imageQuality.reliable" class="quality-warning-banner">
                <span class="warning-icon">
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>
                    <line x1="12" y1="9" x2="12" y2="13"/>
                    <line x1="12" y1="17" x2="12.01" y2="17"/>
                  </svg>
                </span>
                <div class="warning-content">
                  <span class="warning-title">图像质量提示（{{ imageQuality.score }}/100）</span>
                  <span class="warning-text">{{ imageQuality.issues.join('；') }}</span>
                </div>
              </div>

              <ResultDisplay :results="results" :loading="loading" :summary="summary" :image-quality="imageQuality" />
            </div>

            <div class="chat-section">
              <AiChat />
            </div>
          </div>
        </div>

        <div v-else-if="activeTab === 'records'" class="page-content">
          <RecordList />
        </div>

        <div v-else-if="activeTab === 'performance'" class="page-content">
          <div class="performance-container">
            <div class="section-header">
              <div class="section-title-wrapper">
                  <span class="section-icon">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                      <path d="M22 7h-8M22 12h-8M22 17h-8M14 22V2"/>
                    </svg>
                  </span>
                  <h3 class="section-title">模型性能</h3>
                </div>
            </div>
            <div class="performance-content">
              <div class="perf-card">
                <div class="perf-header">
                  <span class="perf-label">训练指标</span>
                </div>
                <div class="perf-grid">
                  <div class="perf-item">
                    <span class="perf-value">{{ modelMetrics.macro_f1.toFixed(3) }}</span>
                    <span class="perf-name">Macro F1</span>
                  </div>
                  <div class="perf-item">
                    <span class="perf-value">{{ modelMetrics.micro_f1.toFixed(3) }}</span>
                    <span class="perf-name">Micro F1</span>
                  </div>
                  <div class="perf-item">
                    <span class="perf-value">{{ modelMetrics.macro_auc.toFixed(3) }}</span>
                    <span class="perf-name">AUC</span>
                  </div>
                  <div class="perf-item">
                    <span class="perf-value">{{ modelMetrics.accuracy.toFixed(3) }}</span>
                    <span class="perf-name">Accuracy</span>
                  </div>
                </div>
              </div>

              <div class="perf-card">
                <div class="perf-header">
                  <span class="perf-label">各类别指标</span>
                </div>
                <div class="class-metrics">
                  <div v-for="(metric, index) in classMetrics" :key="index" class="class-row">
                    <span class="class-name">{{ metric.name }}</span>
                    <div class="class-bar-container">
                      <div class="class-bar" :style="{ width: `${metric.f1 * 100}%` }"></div>
                    </div>
                    <span class="class-f1">{{ metric.f1 }}</span>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>

        <div v-else-if="activeTab === 'settings'" class="page-content">
          <LLMConfig />
        </div>
      </div>
    </main>

    <footer class="app-footer">
      <div class="footer-content">
        <span class="footer-disclaimer">本系统仅供学术研究/毕业设计演示使用，预测结果不能作为临床诊断依据。</span>
        <span class="footer-version">模型：Late Fusion - Focal+AUC (BiomedCLIP + Qwen2.5-1.5B + LoRA)</span>
      </div>
    </footer>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { ElMessage } from 'element-plus'
import ImageUploader from '@/components/ImageUploader.vue'
import ResultDisplay from '@/components/ResultDisplay.vue'
import RecordList from '@/components/RecordList.vue'
import Overview from '@/components/Overview.vue'
import AiChat from '@/components/AiChat.vue'
import LLMConfig from '@/components/LLMConfig.vue'
import { diagnosisApi } from '@/api/diagnosis'
import { modelApi } from '@/api/model'
import type { DiagnosisResult, ImageQuality } from '@/types'

const navTabs: { name: 'overview' | 'diagnosis' | 'records' | 'performance' | 'settings'; label: string }[] = [
  { name: 'overview', label: '概览' },
  { name: 'diagnosis', label: '在线诊断' },
  { name: 'records', label: '病例记录' },
  { name: 'performance', label: '模型性能' },
  { name: 'settings', label: '系统设置' }
]

const currentFile = ref<File | null>(null)
const results = ref<DiagnosisResult[] | null>(null)
const summary = ref('')
const imageQuality = ref<ImageQuality | null>(null)
const positiveCount = ref(0)
const fusionType = ref('late')
const loading = ref(false)
const isPredicting = ref(false)
const generateHeatmap = ref(false)
const activeTab = ref<'overview' | 'diagnosis' | 'records' | 'performance' | 'settings'>('overview')

// 论文第四章实验结果（表13/14: Exp-3 Focal+AUC, 测试集 n=1018）
const modelMetrics = ref({
  macro_f1: 0.1503,
  micro_f1: 0,
  macro_auc: 0.8319,
  accuracy: 0.9228
})

const classMetrics = ref([
  { name: '心影增大', f1: 0.4444 },
  { name: '胸腔积液', f1: 0.3636 },
  { name: '肺炎', f1: 0.3718 },
  { name: '肺浸润', f1: 0.0000 },
  { name: '气胸', f1: 0.0000 },
  { name: '结节', f1: 0.0500 },
  { name: '肺水肿', f1: 0.1600 },
  { name: '肺不张', f1: 0.3128 },
  { name: '正常', f1: 0.8525 }
])

const loadModelPerformance = async () => {
  try {
    const data = await modelApi.getPerformance()
    modelMetrics.value = {
      macro_f1: data.current.macro_f1 || modelMetrics.value.macro_f1,
      micro_f1: data.current.micro_f1 || modelMetrics.value.micro_f1,
      macro_auc: data.current.macro_auc || modelMetrics.value.macro_auc,
      accuracy: data.current.accuracy || modelMetrics.value.accuracy
    }
    if (data.current.per_class && Object.keys(data.current.per_class).length > 0) {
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
      classMetrics.value = Object.entries(data.current.per_class)
        .filter(([key]) => key !== 'no_finding')
        .map(([key, val]) => ({
          name: labelNames[key] || key,
          f1: (val as any).F1 || 0
        }))
      if (data.current.per_class.no_finding) {
        classMetrics.value.push({
          name: '正常',
          f1: (data.current.per_class.no_finding as any).F1 || 0
        })
      }
    }
  } catch (error) {
    // 静默失败，使用默认演示数据
  }
}

const handleFileChange = (file: File | null) => {
  currentFile.value = file
  if (!file) {
    results.value = null
    summary.value = ''
    imageQuality.value = null
    positiveCount.value = 0
  }
}

const predict = async () => {
  if (!currentFile.value || isPredicting.value) return

  isPredicting.value = true
  loading.value = true
  results.value = null
  summary.value = ''
  imageQuality.value = null
  positiveCount.value = 0

  try {
    const data = await diagnosisApi.predict(currentFile.value, {
      generateHeatmap: generateHeatmap.value
    })
    if (data && data.results) {
      results.value = data.results
      summary.value = data.summary || ''
      imageQuality.value = data.image_quality || null
      positiveCount.value = data.positive_count || 0
      fusionType.value = data.fusion_type || 'late'
    } else {
      ElMessage.warning('诊断响应格式异常，请重试')
    }
  } catch (error) {
    ElMessage.error('诊断失败，请检查网络连接或稍后重试')
  } finally {
    loading.value = false
    isPredicting.value = false
  }
}

onMounted(() => {
  loadModelPerformance()
})
</script>

<style lang="scss" scoped>
.app-container {
  min-height: 100vh;
  background-color: var(--color-bg-page);
  display: flex;
  flex-direction: column;
}

.app-header {
  background-color: var(--color-bg-surface);
  border-bottom: 1px solid var(--color-border-light);
  padding: 0 var(--spacing-xl);
  position: sticky;
  top: 0;
  z-index: 100;
  backdrop-filter: blur(10px);
}

.header-content {
  max-width: 1400px;
  margin: 0 auto;
  display: flex;
  align-items: center;
  height: 64px;
  gap: var(--spacing-xl);
}

.header-brand {
  display: flex;
  align-items: center;
  gap: var(--spacing-md);
  cursor: pointer;
  transition: opacity var(--transition-fast);

  &:hover {
    opacity: 0.8;
  }
}

.brand-icon {
  font-size: 24px;
}

.brand-text {
  display: flex;
  flex-direction: column;
}

.brand-title {
  font-size: var(--font-size-lg);
  font-weight: var(--font-weight-semibold);
  color: var(--color-text-primary);
}

.brand-subtitle {
  font-size: var(--font-size-xs);
  color: var(--color-text-muted);
  letter-spacing: 0.5px;
}

.header-nav {
  display: flex;
  gap: var(--spacing-xs);
}

.nav-item {
  position: relative;
  padding: var(--spacing-sm) var(--spacing-lg);
  font-size: var(--font-size-base);
  font-weight: var(--font-weight-medium);
  color: var(--color-text-secondary);
  background: none;
  border: none;
  cursor: pointer;
  transition: all var(--transition-fast);
  border-radius: var(--radius-sm);

  &:hover {
    color: var(--color-text-primary);
    background-color: var(--color-bg-hover);
  }

  &.active {
    color: var(--color-accent);
    background-color: rgba(13, 148, 136, 0.06);
  }
}

.nav-indicator {
  position: absolute;
  bottom: 2px;
  left: 50%;
  transform: translateX(-50%);
  width: 24px;
  height: 3px;
  background-color: var(--color-accent);
  border-radius: 2px;
}

.app-main {
  flex: 1;
  padding: var(--spacing-xl);
}

.main-content {
  max-width: 1400px;
  margin: 0 auto;
}

.page-content {
  margin-top: 0;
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
  font-size: var(--font-size-xl);
}

.section-title {
  font-size: var(--font-size-lg);
  font-weight: var(--font-weight-semibold);
  color: var(--color-text-primary);
  margin: 0;
}

.result-count {
  font-size: var(--font-size-sm);
  color: var(--color-text-muted);
  padding: var(--spacing-xs) var(--spacing-md);
  background-color: var(--color-bg-hover);
  border-radius: var(--radius-sm);
}

.diagnosis-layout {
  display: grid;
  grid-template-columns: 1fr 1fr 400px;
  gap: var(--spacing-xl);
}

.upload-section {
  background-color: var(--color-bg-surface);
  padding: var(--spacing-xl);
  border-radius: var(--radius-lg);
  box-shadow: var(--color-shadow);
}

.upload-area {
  margin-bottom: var(--spacing-lg);
}

.action-area {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: var(--spacing-md);
}

.options-area {
  display: flex;
  justify-content: center;
  width: 100%;
}

.option-item {
  display: flex;
  align-items: center;
  gap: var(--spacing-sm);
  cursor: pointer;
  user-select: none;
}

.option-checkbox {
  width: 16px;
  height: 16px;
  cursor: pointer;
  accent-color: var(--color-accent);
}

.option-label {
  font-size: var(--font-size-sm);
  color: var(--color-text-secondary);
}

.quality-warning-banner {
  display: flex;
  align-items: flex-start;
  gap: var(--spacing-sm);
  padding: var(--spacing-md);
  background-color: rgba(251, 191, 36, 0.08);
  border: 1px solid rgba(251, 191, 36, 0.2);
  border-radius: var(--radius-sm);
  margin-bottom: var(--spacing-lg);
}

.warning-icon {
  color: #d97706;
  flex-shrink: 0;
  margin-top: 1px;
}

.warning-content {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-xs);
}

.warning-title {
  font-size: var(--font-size-sm);
  font-weight: var(--font-weight-semibold);
  color: #92400e;
}

.warning-text {
  font-size: var(--font-size-xs);
  color: #a16207;
  line-height: 1.5;
}

.result-section {
  background-color: var(--color-bg-surface);
  padding: var(--spacing-xl);
  border-radius: var(--radius-lg);
  box-shadow: var(--color-shadow);
}

.chat-section {
  background-color: var(--color-bg-surface);
  border-radius: var(--radius-lg);
  box-shadow: var(--color-shadow);
  overflow: hidden;
}

.performance-container {
  background-color: var(--color-bg-surface);
  padding: var(--spacing-xl);
  border-radius: var(--radius-lg);
  box-shadow: var(--color-shadow);
}

.performance-content {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: var(--spacing-xl);
  margin-top: var(--spacing-lg);
}

.perf-card {
  padding: var(--spacing-lg);
  border: 1px solid var(--color-border-light);
  border-radius: var(--radius-md);
  background-color: rgba(15, 23, 42, 0.02);
}

.perf-header {
  margin-bottom: var(--spacing-lg);
}

.perf-label {
  font-size: var(--font-size-sm);
  color: var(--color-text-muted);
  font-weight: var(--font-weight-medium);
  text-transform: uppercase;
  letter-spacing: 0.5px;
}

.perf-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: var(--spacing-lg);
}

.perf-item {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-xs);
}

.perf-value {
  font-size: var(--font-size-2xl);
  font-family: var(--font-mono);
  color: var(--color-text-primary);
  font-weight: var(--font-weight-semibold);
}

.perf-name {
  font-size: var(--font-size-sm);
  color: var(--color-text-muted);
}

.class-metrics {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-md);
}

.class-row {
  display: flex;
  align-items: center;
  gap: var(--spacing-md);
}

.class-name {
  width: 110px;
  font-size: var(--font-size-sm);
  color: var(--color-text-secondary);
  flex-shrink: 0;
}

.class-bar-container {
  flex: 1;
  height: 8px;
  background-color: var(--color-border-light);
  border-radius: var(--radius-sm);
  overflow: hidden;
}

.class-bar {
  height: 100%;
  background-color: var(--color-accent);
  border-radius: var(--radius-sm);
  transition: width var(--transition-slow);
}

.class-f1 {
  width: 55px;
  font-size: var(--font-size-sm);
  font-family: var(--font-mono);
  color: var(--color-text-primary);
  text-align: right;
}

.app-footer {
  border-top: 1px solid var(--color-border-light);
  padding: var(--spacing-lg) var(--spacing-xl);
  background-color: var(--color-bg-surface);
  margin-top: auto;
}

.footer-content {
  max-width: 1400px;
  margin: 0 auto;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: var(--spacing-xs);
}

.footer-disclaimer {
  font-size: var(--font-size-xs);
  color: var(--color-text-muted);
}

.footer-version {
  font-size: var(--font-size-xs);
  color: var(--color-text-subtle);
}

@media (max-width: 1200px) {
  .diagnosis-layout {
    grid-template-columns: 1fr 1fr;
  }

  .chat-section {
    grid-column: span 2;
    max-height: 400px;
  }
}

@media (max-width: 768px) {
  .app-header {
    padding: 0 var(--spacing-md);
  }

  .header-content {
    gap: var(--spacing-md);
    height: 56px;
  }

  .brand-subtitle {
    display: none;
  }

  .header-nav {
    overflow-x: auto;
    flex: 1;
  }

  .nav-item {
    padding: var(--spacing-sm) var(--spacing-md);
    white-space: nowrap;
  }

  .app-main {
    padding: var(--spacing-lg);
  }

  .diagnosis-layout {
    grid-template-columns: 1fr;
  }

  .chat-section {
    grid-column: span 1;
    max-height: 400px;
  }

  .performance-content {
    grid-template-columns: 1fr;
  }

  .class-name {
    width: 80px;
    font-size: var(--font-size-xs);
  }

  .class-f1 {
    width: 45px;
    font-size: var(--font-size-xs);
  }
}
</style>
