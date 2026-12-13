<template>
  <div class="records-container">
    <div class="records-header">
      <div class="section-title-wrapper">
        <span class="section-icon">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <rect x="3" y="3" width="18" height="18" rx="2"/>
            <line x1="9" y1="9" x2="15" y2="9"/>
            <line x1="9" y1="13" x2="15" y2="13"/>
            <line x1="9" y1="17" x2="12" y2="17"/>
          </svg>
        </span>
        <h3 class="section-title">病例记录</h3>
      </div>
      <div class="header-actions">
        <el-input
          v-model="searchQuery"
          placeholder="搜索病例ID..."
          class="search-input"
          clearable
          aria-label="搜索病例记录"
          @keyup.enter="loadRecords"
        >
          <template #prefix>
            <span class="search-icon">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <circle cx="11" cy="11" r="8"/>
                <line x1="21" y1="21" x2="16.65" y2="16.65"/>
              </svg>
            </span>
          </template>
        </el-input>
      </div>
    </div>

    <div v-if="loading" class="loading-state">
      <div class="loading-spinner"></div>
      <span class="loading-text">加载记录中...</span>
    </div>

    <div v-else-if="records.length === 0" class="empty-state">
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

    <div v-else class="records-content">
      <div class="records-list">
        <div 
          v-for="record in records" 
          :key="record.id" 
          class="record-card"
          @click="viewRecord(record)"
        >
          <div class="record-header">
            <div class="record-id">
              <span class="id-label">病例ID</span>
              <span class="id-value">#{{ record.id }}</span>
            </div>
            <div class="record-date">
              <span class="date-label">诊断时间</span>
              <span class="date-value">{{ formatDate(record.createdAt || record.createTime) }}</span>
            </div>
          </div>

          <div class="record-image">
            <img 
              v-if="record.imageUrl || record.imagePath" 
              :src="record.imageUrl || record.imagePath" 
              :alt="`胸片 ${record.id}`"
              class="image-thumb"
            />
            <div v-else class="image-placeholder">
              <span class="placeholder-icon">
                <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                  <rect x="2" y="3" width="20" height="18" rx="2"/>
                  <path d="M6 8h12M6 12h12M6 16h8"/>
                </svg>
              </span>
            </div>
          </div>

          <div class="record-results">
            <div class="results-header">
              <span class="results-title">诊断结果</span>
              <span 
                class="results-count" 
                :class="{ positive: getPositiveCount(record.results || []) > 0 }"
              >
                阳性 {{ getPositiveCount(record.results || []) }} / {{ (record.results || []).length }}
              </span>
            </div>
            <div class="results-tags">
              <span
                v-for="result in (record.results || []).slice(0, 4)"
                :key="result.label"
                class="result-tag"
                :class="{ positive: result.is_positive }"
              >
                {{ labelNames[result.label] }}
              </span>
              <span v-if="(record.results || []).length > 4" class="results-more">
                +{{ (record.results || []).length - 4 }}
              </span>
            </div>
          </div>

          <div class="record-footer">
            <span class="record-status" :class="{ positive: getPositiveCount(record.results || []) > 0 }">
              {{ getPositiveCount(record.results || []) > 0 ? '异常' : '正常' }}
            </span>
            <el-button text @click.stop="viewRecord(record)" class="view-btn">
              查看详情
            </el-button>
            <el-button text type="danger" @click.stop="handleDelete(record.id)" class="delete-btn">
              删除
            </el-button>
          </div>
        </div>
      </div>

      <div class="pagination-wrapper">
        <el-pagination
          v-model:current-page="currentPage"
          v-model:page-size="pageSize"
          :total="total"
          :page-sizes="[10, 20, 50]"
          layout="total, sizes, prev, pager, next, jumper"
          @size-change="loadRecords"
          @current-change="loadRecords"
        />
      </div>
    </div>

    <el-dialog 
      v-model="dialogVisible" 
      :title="`病例详情 #${selectedRecord?.id}`"
      width="600px"
      class="record-dialog"
    >
      <div v-if="selectedRecord" class="dialog-content">
        <div class="dialog-image">
          <img 
            v-if="selectedRecord.imageUrl || selectedRecord.imagePath" 
            :src="selectedRecord.imageUrl || selectedRecord.imagePath" 
            :alt="`胸片 ${selectedRecord.id}`"
            class="full-image"
          />
          <div v-else class="image-placeholder-lg">
            <span class="placeholder-icon">🩻</span>
          </div>
        </div>
        <div class="dialog-info">
          <div class="info-row">
            <span class="info-label">诊断时间</span>
            <span class="info-value">{{ formatDate(selectedRecord.createdAt || selectedRecord.createTime) }}</span>
          </div>
          <div class="info-row">
            <span class="info-label">检测指标</span>
            <span class="info-value">{{ (selectedRecord.results || []).length }} 项</span>
          </div>
        </div>
        <div class="dialog-results">
          <h4 class="results-heading">详细结果</h4>
          <div class="detail-results">
            <div 
              v-for="result in (selectedRecord.results || [])" 
              :key="result.label"
              class="detail-row"
            >
              <span class="detail-name">{{ labelNames[result.label] }}</span>
              <div class="detail-bar-container">
                <div 
                  class="detail-bar" 
                  :class="{ positive: result.is_positive }"
                  :style="{ width: `${result.probability * 100}%` }"
                ></div>
              </div>
              <span 
                class="detail-prob" 
                :class="{ positive: result.is_positive }"
              >
                {{ (result.probability * 100).toFixed(1) }}%
              </span>
            </div>
          </div>
        </div>
      </div>
    </el-dialog>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { diagnosisApi } from '@/api/diagnosis'
import type { DiagnosisRecord } from '@/types'

const records = ref<DiagnosisRecord[]>([])
const total = ref(0)
const currentPage = ref(1)
const pageSize = ref(10)
const searchQuery = ref('')
const loading = ref(false)
const dialogVisible = ref(false)
const selectedRecord = ref<DiagnosisRecord | null>(null)

const labelNames: Record<string, string> = {
  cardiomegaly: '心影增大',
  effusion: '胸腔积液',
  pneumonia: '肺炎',
  pneumothorax: '气胸',
  nodule: '结节',
  edema: '肺水肿',
  atelectasis: '肺不张',
  no_finding: '正常'
}

const getPositiveCount = (results: { is_positive: boolean | null }[]) => {
  return results.filter(r => r.is_positive === true).length
}

const formatDate = (dateStr: string) => {
  const date = new Date(dateStr)
  return `${date.getFullYear()}-${(date.getMonth() + 1).toString().padStart(2, '0')}-${date.getDate().toString().padStart(2, '0')} ${date.getHours().toString().padStart(2, '0')}:${date.getMinutes().toString().padStart(2, '0')}`
}

const loadRecords = async () => {
  loading.value = true
  try {
    const response = await diagnosisApi.getRecords({
      page: currentPage.value,
      size: pageSize.value,
      keyword: searchQuery.value
    })
    if (response.code === 200) {
      records.value = response.data.records || []
      total.value = response.data.total || 0
    }
  } catch (error) {
    // 静默失败，记录页不应阻断主流程
  } finally {
    loading.value = false
  }
}

const viewRecord = (record: DiagnosisRecord) => {
  selectedRecord.value = record
  dialogVisible.value = true
}

const handleDelete = async (id: number) => {
  try {
    await ElMessageBox.confirm('确定要删除这条诊断记录吗？此操作不可恢复。', '确认删除', {
      confirmButtonText: '确定',
      cancelButtonText: '取消',
      type: 'warning'
    })
    const response = await diagnosisApi.deleteRecord(id)
    if (response.code === 200) {
      ElMessage.success('删除成功')
      loadRecords()
    } else {
      ElMessage.error(response.message || '删除失败')
    }
  } catch (error) {
    if (error !== 'cancel') {
      ElMessage.error('删除失败')
    }
  }
}

onMounted(() => {
  loadRecords()
})
</script>

<style lang="scss" scoped>
.records-container {
  width: 100%;
}

.records-header {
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

.header-actions {
  display: flex;
  gap: var(--spacing-md);
}

.search-input {
  width: 240px;
}

.search-icon {
  font-size: var(--font-size-base);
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

.records-content {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-lg);
}

.records-list {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: var(--spacing-lg);
}

.record-card {
  background-color: var(--color-bg-surface);
  border-radius: var(--radius-lg);
  padding: var(--spacing-lg);
  box-shadow: var(--color-shadow);
  cursor: pointer;
  transition: all var(--transition-normal);

  &:hover {
    box-shadow: var(--color-shadow-hover);
    transform: translateY(-2px);
  }
}

.record-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  margin-bottom: var(--spacing-md);
  padding-bottom: var(--spacing-md);
  border-bottom: 1px solid var(--color-border-light);
}

.record-id {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-xs);
}

.id-label {
  font-size: var(--font-size-xs);
  color: var(--color-text-muted);
}

.id-value {
  font-size: var(--font-size-base);
  font-weight: var(--font-weight-semibold);
  font-family: var(--font-mono);
  color: var(--color-text-primary);
}

.record-date {
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  gap: var(--spacing-xs);
}

.date-label {
  font-size: var(--font-size-xs);
  color: var(--color-text-muted);
}

.date-value {
  font-size: var(--font-size-xs);
  color: var(--color-text-secondary);
}

.record-image {
  margin-bottom: var(--spacing-md);
}

.image-thumb {
  width: 100%;
  height: 160px;
  object-fit: cover;
  border-radius: var(--radius-md);
  background-color: var(--color-bg-hover);
}

.image-placeholder {
  width: 100%;
  height: 160px;
  display: flex;
  align-items: center;
  justify-content: center;
  background-color: var(--color-bg-hover);
  border-radius: var(--radius-md);
}

.placeholder-icon {
  font-size: 48px;
  opacity: 0.5;
}

.record-results {
  margin-bottom: var(--spacing-md);
}

.results-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: var(--spacing-sm);
}

.results-title {
  font-size: var(--font-size-sm);
  font-weight: var(--font-weight-medium);
  color: var(--color-text-secondary);
}

.results-count {
  font-size: var(--font-size-xs);
  padding: 2px 8px;
  border-radius: var(--radius-sm);
  background-color: rgba(16, 185, 129, 0.08);
  color: var(--color-success);

  &.positive {
    background-color: rgba(239, 68, 68, 0.08);
    color: var(--color-danger);
  }
}

.results-tags {
  display: flex;
  flex-wrap: wrap;
  gap: var(--spacing-xs);
}

.result-tag {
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

.results-more {
  font-size: var(--font-size-xs);
  color: var(--color-text-muted);
  padding: 2px 4px;
}

.record-footer {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding-top: var(--spacing-md);
  border-top: 1px solid var(--color-border-light);
}

.record-status {
  font-size: var(--font-size-xs);
  font-weight: var(--font-weight-medium);
  padding: 2px 8px;
  border-radius: var(--radius-sm);
  background-color: rgba(16, 185, 129, 0.08);
  color: var(--color-success);

  &.positive {
    background-color: rgba(239, 68, 68, 0.08);
    color: var(--color-danger);
  }
}

.view-btn {
  padding: var(--spacing-xs) var(--spacing-md);
}

.delete-btn {
  color: var(--color-danger);
}

.pagination-wrapper {
  display: flex;
  justify-content: center;
  padding-top: var(--spacing-md);
}

.record-dialog {
  :deep(.el-dialog) {
    border-radius: var(--radius-lg);
  }
}

.dialog-content {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-lg);
}

.dialog-image {
  width: 100%;
}

.full-image {
  width: 100%;
  max-height: 300px;
  object-fit: contain;
  border-radius: var(--radius-md);
  background-color: var(--color-bg-hover);
}

.image-placeholder-lg {
  width: 100%;
  height: 200px;
  display: flex;
  align-items: center;
  justify-content: center;
  background-color: var(--color-bg-hover);
  border-radius: var(--radius-md);
}

.dialog-info {
  display: flex;
  gap: var(--spacing-xl);
}

.info-row {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-xs);
}

.info-label {
  font-size: var(--font-size-xs);
  color: var(--color-text-muted);
}

.info-value {
  font-size: var(--font-size-base);
  font-weight: var(--font-weight-medium);
  color: var(--color-text-primary);
}

.dialog-results {
  margin-top: var(--spacing-md);
}

.results-heading {
  font-size: var(--font-size-base);
  font-weight: var(--font-weight-semibold);
  color: var(--color-text-primary);
  margin: 0 0 var(--spacing-md);
}

.detail-results {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-sm);
}

.detail-row {
  display: flex;
  align-items: center;
  gap: var(--spacing-md);
}

.detail-name {
  width: 80px;
  font-size: var(--font-size-sm);
  color: var(--color-text-secondary);
}

.detail-bar-container {
  flex: 1;
  height: 6px;
  background-color: var(--color-border-light);
  border-radius: var(--radius-sm);
  overflow: hidden;
}

.detail-bar {
  height: 100%;
  background-color: var(--color-accent);
  border-radius: var(--radius-sm);

  &.positive {
    background-color: var(--color-danger);
  }
}

.detail-prob {
  width: 60px;
  font-size: var(--font-size-sm);
  font-family: var(--font-mono);
  color: var(--color-text-primary);
  text-align: right;

  &.positive {
    color: var(--color-danger);
  }
}

@media (max-width: 1200px) {
  .records-list {
    grid-template-columns: repeat(2, 1fr);
  }
}

@media (max-width: 768px) {
  .records-list {
    grid-template-columns: 1fr;
  }

  .records-header {
    flex-direction: column;
    align-items: flex-start;
    gap: var(--spacing-md);
  }

  .search-input {
    width: 100%;
  }

  .dialog-info {
    flex-direction: column;
    gap: var(--spacing-md);
  }
}
</style>