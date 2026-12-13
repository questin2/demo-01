<template>
  <div class="result-container">
    <div v-if="loading" class="loading-state">
      <div class="loading-spinner"></div>
      <span class="loading-text">正在分析影像特征...</span>
    </div>

    <div v-else-if="!results || results.length === 0" class="empty-state">
      <span class="empty-icon">
        <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
          <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
          <polyline points="17 8 12 3 7 8"/>
          <line x1="12" y1="3" x2="12" y2="15"/>
        </svg>
      </span>
      <span class="empty-text">请上传胸片并点击诊断按钮</span>
    </div>

    <div v-else class="results-content">
      <div class="results-summary">
        <div class="summary-item high-risk">
          <span class="summary-label">高风险</span>
          <span class="summary-value">{{ highRiskCount }}</span>
        </div>
        <div class="summary-divider"></div>
        <div class="summary-item suspected">
          <span class="summary-label">疑似</span>
          <span class="summary-value">{{ suspectedCount }}</span>
        </div>
        <div class="summary-divider"></div>
        <div class="summary-item">
          <span class="summary-label">总指标数</span>
          <span class="summary-value">{{ results.length }}</span>
        </div>
      </div>

      <div v-if="summary" class="ai-summary-card">
        <div class="summary-header">
          <span class="summary-icon">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <rect x="2" y="3" width="20" height="14" rx="2"/>
              <path d="M8 21h8M12 17v4"/>
            </svg>
          </span>
          <span class="summary-title">AI 诊断总结</span>
        </div>
        <div class="summary-content">{{ summary }}</div>
      </div>

      <div v-if="highRiskResults.length" class="result-group">
        <div class="result-group-header high-risk">
          <span class="group-dot"></span>
          <span class="group-title">高风险阳性发现（≥80%）</span>
        </div>
        <div class="results-list">
          <div 
            v-for="(result, index) in highRiskResults" 
            :key="result.label" 
            class="result-card high-risk"
            :style="{ animationDelay: `${index * 50}ms` }"
          >
            <div class="result-header" @click="(result.explanation || result.heatmap) && toggleExpand(result.label)" :class="{ 'cursor-pointer': result.explanation || result.heatmap }">
              <div class="result-indicator high-risk">!</div>
              <div class="result-info">
                <span class="result-name">{{ labelNames[result.label] }}</span>
                <span class="result-english">{{ result.label }}</span>
              </div>
              <button 
                v-if="result.explanation || result.heatmap" 
                class="expand-btn"
                @click.stop="toggleExpand(result.label)"
                :class="{ expanded: expandedLabels.includes(result.label) }"
              >
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                  <polyline points="6 9 12 15 18 9"/>
                </svg>
              </button>
            </div>

            <div class="result-bar-container">
              <div class="result-bar-track">
                <div 
                  class="result-bar-fill high-risk" 
                  :style="{ width: `${result.probability * 100}%` }"
                ></div>
              </div>
            </div>

            <div class="result-footer">
              <div class="probability-info">
                <span class="probability-label">概率</span>
                <span class="probability-value high-risk">
                  {{ (result.probability * 100).toFixed(1) }}%
                </span>
              </div>
              <div class="risk-badge high-risk">高风险</div>
            </div>

            <div 
              v-if="(result.explanation || result.heatmap) && expandedLabels.includes(result.label)" 
              class="result-explanation"
            >
              <div v-if="result.heatmap" class="heatmap-section">
                <div class="heatmap-header">
                  <span class="heatmap-icon">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                      <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                      <polyline points="14 2 14 8 20 8"/>
                      <circle cx="12" cy="18" r="2"/>
                      <path d="M12 14v-4"/>
                    </svg>
                  </span>
                  <span class="heatmap-title">Grad-CAM 热力图</span>
                  <span class="heatmap-hint">红色区域为模型关注重点</span>
                </div>
                <div class="heatmap-image-wrapper">
                  <img :src="result.heatmap" :alt="labelNames[result.label] + '热力图'" class="heatmap-image" />
                </div>
              </div>

              <div v-if="result.explanation" class="explanation-section">
                <div class="explanation-header">
                  <span class="explanation-icon">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                      <circle cx="12" cy="12" r="10"/>
                      <path d="M12 16v-4M12 8h.01"/>
                    </svg>
                  </span>
                  <span class="explanation-title">AI 诊断解释</span>
                </div>
                <div class="explanation-text">{{ result.explanation }}</div>
              </div>
            </div>
          </div>
        </div>
      </div>

      <div v-if="suspectedResults.length" class="result-group">
        <div class="result-group-header suspected">
          <span class="group-dot"></span>
          <span class="group-title">需注意的疑似病灶（50%-80%）</span>
        </div>
        <div class="results-list">
          <div 
            v-for="(result, index) in suspectedResults" 
            :key="result.label" 
            class="result-card suspected"
            :style="{ animationDelay: `${(highRiskCount + index) * 50}ms` }"
          >
            <div class="result-header" @click="(result.explanation || result.heatmap) && toggleExpand(result.label)" :class="{ 'cursor-pointer': result.explanation || result.heatmap }">
              <div class="result-indicator suspected">?</div>
              <div class="result-info">
                <span class="result-name">{{ labelNames[result.label] }}</span>
                <span class="result-english">{{ result.label }}</span>
              </div>
              <button 
                v-if="result.explanation || result.heatmap" 
                class="expand-btn"
                @click.stop="toggleExpand(result.label)"
                :class="{ expanded: expandedLabels.includes(result.label) }"
              >
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                  <polyline points="6 9 12 15 18 9"/>
                </svg>
              </button>
            </div>

            <div class="result-bar-container">
              <div class="result-bar-track">
                <div 
                  class="result-bar-fill suspected" 
                  :style="{ width: `${result.probability * 100}%` }"
                ></div>
              </div>
            </div>

            <div class="result-footer">
              <div class="probability-info">
                <span class="probability-label">概率</span>
                <span class="probability-value suspected">
                  {{ (result.probability * 100).toFixed(1) }}%
                </span>
              </div>
              <div class="risk-badge suspected">疑似</div>
            </div>

            <div 
              v-if="(result.explanation || result.heatmap) && expandedLabels.includes(result.label)" 
              class="result-explanation"
            >
              <div v-if="result.heatmap" class="heatmap-section">
                <div class="heatmap-header">
                  <span class="heatmap-icon">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                      <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                      <polyline points="14 2 14 8 20 8"/>
                      <circle cx="12" cy="18" r="2"/>
                      <path d="M12 14v-4"/>
                    </svg>
                  </span>
                  <span class="heatmap-title">Grad-CAM 热力图</span>
                  <span class="heatmap-hint">红色区域为模型关注重点</span>
                </div>
                <div class="heatmap-image-wrapper">
                  <img :src="result.heatmap" :alt="labelNames[result.label] + '热力图'" class="heatmap-image" />
                </div>
              </div>

              <div v-if="result.explanation" class="explanation-section">
                <div class="explanation-header">
                  <span class="explanation-icon">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                      <circle cx="12" cy="12" r="10"/>
                      <path d="M12 16v-4M12 8h.01"/>
                    </svg>
                  </span>
                  <span class="explanation-title">AI 诊断解释</span>
                </div>
                <div class="explanation-text">{{ result.explanation }}</div>
              </div>
            </div>
          </div>
        </div>
      </div>

      <div v-if="normalResults.length" class="result-group">
        <div class="result-group-header normal">
          <span class="group-dot"></span>
          <span class="group-title">其他评估结果</span>
        </div>
        <div class="results-list">
          <div 
            v-for="(result, index) in normalResults" 
            :key="result.label" 
            class="result-card normal"
            :style="{ animationDelay: `${(highRiskCount + suspectedCount + index) * 50}ms` }"
          >
            <div class="result-header">
              <div class="result-indicator normal">-</div>
              <div class="result-info">
                <span class="result-name">{{ labelNames[result.label] }}</span>
                <span class="result-english">{{ result.label }}</span>
              </div>
            </div>

            <div class="result-bar-container">
              <div class="result-bar-track">
                <div 
                  class="result-bar-fill normal" 
                  :style="{ width: `${result.probability * 100}%` }"
                ></div>
              </div>
            </div>

            <div class="result-footer">
              <div class="probability-info">
                <span class="probability-label">概率</span>
                <span class="probability-value normal">
                  {{ (result.probability * 100).toFixed(1) }}%
                </span>
              </div>
              <div class="risk-badge normal">低风险</div>
            </div>
          </div>
        </div>
      </div>

      <div class="results-note">
        <span class="note-icon">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <circle cx="12" cy="12" r="10"/>
            <path d="M12 16v-4M12 8h.01"/>
          </svg>
        </span>
        <span class="note-text">本系统仅供学术研究使用，预测结果不能作为临床诊断依据。请务必前往正规医疗机构，由专业医师进行诊断和治疗。</span>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, ref } from 'vue'
import type { DiagnosisResult, ImageQuality } from '@/types'

const props = defineProps<{
  results: DiagnosisResult[] | null
  loading: boolean
  summary?: string
  imageQuality?: ImageQuality | null
}>()

const expandedLabels = ref<string[]>([])

const toggleExpand = (label: string) => {
  const index = expandedLabels.value.indexOf(label)
  if (index === -1) {
    expandedLabels.value.push(label)
  } else {
    expandedLabels.value.splice(index, 1)
  }
}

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

const highRiskResults = computed(() => {
  if (!props.results) return []
  return props.results
    .filter(r => r.risk_level === 'high_risk')
    .sort((a, b) => b.probability - a.probability)
})

const suspectedResults = computed(() => {
  if (!props.results) return []
  return props.results
    .filter(r => r.risk_level === 'suspected')
    .sort((a, b) => b.probability - a.probability)
})

const normalResults = computed(() => {
  if (!props.results) return []
  return props.results
    .filter(r => !['high_risk', 'suspected'].includes(r.risk_level))
    .sort((a, b) => b.probability - a.probability)
})

const highRiskCount = computed(() => highRiskResults.value.length)
const suspectedCount = computed(() => suspectedResults.value.length)
</script>

<style lang="scss" scoped>
.result-container {
  width: 100%;
}

.loading-state {
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: var(--spacing-2xl);
  gap: var(--spacing-md);
}

.loading-spinner {
  width: 40px;
  height: 40px;
  border: 3px solid var(--color-border-light);
  border-top-color: var(--color-accent);
  border-radius: 50%;
  animation: spin 1s linear infinite;
}

@keyframes spin {
  to {
    transform: rotate(360deg);
  }
}

.loading-text {
  font-size: var(--font-size-base);
  color: var(--color-text-muted);
}

.empty-state {
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: var(--spacing-2xl);
  gap: var(--spacing-md);
}

.empty-icon {
  font-size: var(--font-size-3xl);
}

.empty-text {
  font-size: var(--font-size-base);
  color: var(--color-text-muted);
}

.results-content {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-lg);
}

.results-summary {
  display: flex;
  justify-content: center;
  align-items: center;
  gap: var(--spacing-lg);
  padding: var(--spacing-lg);
  background-color: rgba(15, 23, 42, 0.03);
  border-radius: var(--radius-md);
}

.summary-item {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: var(--spacing-xs);
}

.summary-label {
  font-size: var(--font-size-xs);
  color: var(--color-text-muted);
}

.summary-value {
  font-size: var(--font-size-xl);
  font-weight: var(--font-weight-bold);
  font-family: var(--font-mono);
  color: var(--color-text-primary);

  &.high-risk {
    color: #dc2626;
  }

  &.suspected {
    color: #d97706;
  }
}

.summary-divider {
  width: 1px;
  height: 40px;
  background-color: var(--color-border-light);
}

.result-group {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-md);
}

.result-group-header {
  display: flex;
  align-items: center;
  gap: var(--spacing-sm);

  .group-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;

    &.high-risk {
      background-color: #dc2626;
      box-shadow: 0 0 0 3px rgba(220, 38, 38, 0.15);
    }

    &.suspected {
      background-color: #d97706;
      box-shadow: 0 0 0 3px rgba(217, 119, 6, 0.15);
    }

    &.normal {
      background-color: #10b981;
      box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.15);
    }
  }

  .group-title {
    font-size: var(--font-size-sm);
    font-weight: var(--font-weight-semibold);
    color: var(--color-text-primary);
  }
}

.ai-summary-card {
  padding: var(--spacing-lg);
  background: linear-gradient(135deg, rgba(13, 148, 136, 0.06), rgba(13, 148, 136, 0.02));
  border: 1px solid rgba(13, 148, 136, 0.15);
  border-radius: var(--radius-md);
}

.summary-header {
  display: flex;
  align-items: center;
  gap: var(--spacing-sm);
  margin-bottom: var(--spacing-sm);
}

.summary-icon {
  color: var(--color-accent);
}

.summary-title {
  font-size: var(--font-size-base);
  font-weight: var(--font-weight-semibold);
  color: var(--color-text-primary);
}

.summary-content {
  font-size: var(--font-size-sm);
  line-height: 1.7;
  color: var(--color-text-secondary);
  white-space: pre-wrap;
}

.results-list {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-md);
}

.result-card {
  padding: var(--spacing-lg);
  background-color: rgba(15, 23, 42, 0.02);
  border-radius: var(--radius-md);
  border: 1px solid transparent;
  animation: slideIn 0.3s ease-out forwards;
  opacity: 0;
  transform: translateY(10px);
  transition: all var(--transition-normal);

  &:hover {
    background-color: rgba(15, 23, 42, 0.05);
  }

  &.high-risk {
    background-color: rgba(220, 38, 38, 0.04);
    border-color: rgba(220, 38, 38, 0.15);
  }

  &.suspected {
    background-color: rgba(217, 119, 6, 0.04);
    border-color: rgba(217, 119, 6, 0.15);
  }

  &.normal {
    background-color: rgba(16, 185, 129, 0.02);
    border-color: rgba(16, 185, 129, 0.08);
  }
}

@keyframes slideIn {
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

.result-header {
  display: flex;
  align-items: center;
  gap: var(--spacing-md);
  margin-bottom: var(--spacing-md);

  &.cursor-pointer {
    cursor: pointer;
  }
}

.result-indicator {
  width: 28px;
  height: 28px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: var(--font-size-sm);
  font-weight: var(--font-weight-bold);
  background-color: rgba(16, 185, 129, 0.1);
  color: var(--color-success);

  &.high-risk {
    background-color: rgba(220, 38, 38, 0.1);
    color: #dc2626;
  }

  &.suspected {
    background-color: rgba(217, 119, 6, 0.1);
    color: #d97706;
  }

  &.normal {
    background-color: rgba(16, 185, 129, 0.1);
    color: #10b981;
  }
}

.result-info {
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: var(--spacing-xs);
}

.result-name {
  font-size: var(--font-size-base);
  font-weight: var(--font-weight-semibold);
  color: var(--color-text-primary);
}

.result-english {
  font-size: var(--font-size-xs);
  color: var(--color-text-muted);
  font-family: var(--font-mono);
}

.expand-btn {
  flex-shrink: 0;
  width: 32px;
  height: 32px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: transparent;
  border: none;
  border-radius: var(--radius-sm);
  color: var(--color-text-muted);
  cursor: pointer;
  transition: all var(--transition-fast);

  &:hover {
    background: rgba(15, 23, 42, 0.06);
    color: var(--color-text-primary);
  }

  &.expanded {
    transform: rotate(180deg);
  }
}

.result-bar-container {
  margin-bottom: var(--spacing-md);
}

.result-bar-track {
  position: relative;
  height: 8px;
  background-color: var(--color-border-light);
  border-radius: var(--radius-sm);
  overflow: visible;
}

.result-bar-fill {
  height: 100%;
  background-color: var(--color-accent);
  border-radius: var(--radius-sm);
  transition: width var(--transition-slow);

  &.high-risk {
    background-color: #dc2626;
  }

  &.suspected {
    background-color: #d97706;
  }

  &.normal {
    background-color: #10b981;
  }
}

.result-footer {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.probability-info {
  display: flex;
  align-items: center;
  gap: var(--spacing-sm);
}

.probability-label {
  font-size: var(--font-size-xs);
  color: var(--color-text-muted);
}

.probability-value {
  font-size: var(--font-size-base);
  font-weight: var(--font-weight-semibold);
  font-family: var(--font-mono);
  color: var(--color-text-primary);

  &.high-risk {
    color: #dc2626;
  }

  &.suspected {
    color: #d97706;
  }

  &.normal {
    color: #10b981;
  }
}

.risk-badge {
  font-size: 11px;
  font-weight: var(--font-weight-medium);
  padding: 3px 8px;
  border-radius: 999px;

  &.high-risk {
    background-color: rgba(220, 38, 38, 0.1);
    color: #dc2626;
  }

  &.suspected {
    background-color: rgba(217, 119, 6, 0.1);
    color: #d97706;
  }

  &.normal {
    background-color: rgba(16, 185, 129, 0.1);
    color: #10b981;
  }
}

.result-explanation {
  margin-top: var(--spacing-md);
  padding-top: var(--spacing-md);
  border-top: 1px dashed var(--color-border-light);
  animation: fadeIn 0.3s ease;
}

@keyframes fadeIn {
  from {
    opacity: 0;
    transform: translateY(-5px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

.explanation-header {
  display: flex;
  align-items: center;
  gap: var(--spacing-xs);
  margin-bottom: var(--spacing-xs);
}

.explanation-icon {
  color: var(--color-accent);
}

.explanation-title {
  font-size: var(--font-size-xs);
  font-weight: var(--font-weight-semibold);
  color: var(--color-accent);
}

.explanation-text {
  font-size: var(--font-size-sm);
  line-height: 1.7;
  color: var(--color-text-secondary);
  white-space: pre-wrap;
}

.heatmap-section {
  margin-bottom: var(--spacing-md);
  padding-bottom: var(--spacing-md);
  border-bottom: 1px dashed var(--color-border-light);
}

.heatmap-header {
  display: flex;
  align-items: center;
  gap: var(--spacing-xs);
  margin-bottom: var(--spacing-sm);
  flex-wrap: wrap;
}

.heatmap-icon {
  color: #dc2626;
}

.heatmap-title {
  font-size: var(--font-size-xs);
  font-weight: var(--font-weight-semibold);
  color: #dc2626;
}

.heatmap-hint {
  font-size: var(--font-size-xs);
  color: var(--color-text-muted);
  margin-left: auto;
}

.heatmap-image-wrapper {
  width: 100%;
  border-radius: var(--radius-sm);
  overflow: hidden;
  background-color: rgba(15, 23, 42, 0.03);
  border: 1px solid var(--color-border-light);
}

.heatmap-image {
  width: 100%;
  height: auto;
  display: block;
}

.explanation-section {
  margin-top: var(--spacing-sm);
}

.results-note {
  display: flex;
  align-items: flex-start;
  gap: var(--spacing-sm);
  padding: var(--spacing-md);
  background-color: rgba(251, 191, 36, 0.08);
  border: 1px solid rgba(251, 191, 36, 0.15);
  border-radius: var(--radius-sm);
}

.note-icon {
  font-size: var(--font-size-base);
  flex-shrink: 0;
  color: #d97706;
}

.note-text {
  font-size: var(--font-size-xs);
  color: #92400e;
  line-height: 1.5;
}
</style>