<template>
  <div class="uploader-container">
    <div
      class="upload-area"
      :class="{ dragging: isDragging }"
      @click="triggerFileSelect"
      @dragover.prevent="isDragging = true"
      @dragleave.prevent="isDragging = false"
      @drop.prevent="handleDrop"
    >
      <input
        ref="fileInputRef"
        type="file"
        class="file-input"
        accept="image/jpeg,image/png"
        @change="handleInputChange"
      />

      <div v-if="!previewUrl" class="upload-placeholder">
        <span class="upload-icon">
          <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
            <rect x="3" y="3" width="18" height="18" rx="2"/>
            <circle cx="8.5" cy="8.5" r="1.5"/>
            <polyline points="21 15 16 10 5 21"/>
          </svg>
        </span>
        <div class="upload-text">
          <span class="upload-title">拖拽胸片到此处</span>
          <span class="upload-hint">或点击选择文件</span>
        </div>
        <span class="upload-format">支持 JPG、PNG 格式，最大 10MB</span>
      </div>

      <div v-else class="upload-preview">
        <img :src="previewUrl" class="preview-image" :alt="fileName || '上传的胸片预览'" />
        <div class="preview-overlay">
          <button type="button" class="reupload-btn" @click.stop="clearFile">
            更换图片
          </button>
        </div>
        <div class="preview-info">
          <span class="file-name">{{ fileName }}</span>
          <span class="file-size">{{ fileSize }}</span>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, onUnmounted } from 'vue'
import { ElMessage } from 'element-plus'

const emit = defineEmits<{
  (e: 'file-change', file: File | null): void
}>()

const fileInputRef = ref<HTMLInputElement | null>(null)
const previewUrl = ref<string>('')
const fileName = ref('')
const fileSize = ref('')
const isDragging = ref(false)

const ALLOWED_TYPES = ['image/jpeg', 'image/png'] as const
const MAX_SIZE = 10 * 1024 * 1024 // 10 MB

let objectUrl: string | null = null

const triggerFileSelect = () => {
  if (fileInputRef.value) {
    fileInputRef.value.click()
  }
}

const handleInputChange = (event: Event) => {
  const target = event.target as HTMLInputElement
  const file = target.files?.[0]
  if (file) {
    processFile(file)
  }
  target.value = ''
}

const processFile = (file: File) => {
  if (!ALLOWED_TYPES.includes(file.type)) {
    ElMessage.error('仅支持 JPG、PNG 格式的图像文件')
    return
  }

  if (file.size > MAX_SIZE) {
    ElMessage.error('图片大小不能超过 10MB')
    return
  }

  // 清理之前的 blob URL
  if (objectUrl) {
    URL.revokeObjectURL(objectUrl)
  }

  objectUrl = URL.createObjectURL(file)
  previewUrl.value = objectUrl
  fileName.value = file.name
  fileSize.value = formatSize(file.size)
  emit('file-change', file)
}

const formatSize = (bytes: number) => {
  if (bytes < 1024) {
    return `${bytes} B`
  } else if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`
  } else {
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
  }
}

const clearFile = () => {
  if (objectUrl) {
    URL.revokeObjectURL(objectUrl)
    objectUrl = null
  }
  previewUrl.value = ''
  fileName.value = ''
  fileSize.value = ''
  if (fileInputRef.value) {
    fileInputRef.value.value = ''
  }
  emit('file-change', null)
}

// 拖拽事件处理
const handleDrop = (e: DragEvent) => {
  isDragging.value = false

  const files = e.dataTransfer?.files
  if (files && files.length > 0) {
    processFile(files[0])
  }
}

onUnmounted(() => {
  if (objectUrl) {
    URL.revokeObjectURL(objectUrl)
  }
})
</script>

<style lang="scss" scoped>
.uploader-container {
  width: 100%;
}

.upload-area {
  display: block;
  width: 100%;
  cursor: pointer;
  border: 2px dashed var(--color-border);
  border-radius: var(--radius-lg);
  background: var(--color-bg-secondary);
  transition: all var(--transition-fast);

  &:hover {
    border-color: var(--color-accent);
    background: rgba(13, 148, 136, 0.04);
  }

  &.dragging {
    border-color: var(--color-accent);
    background: rgba(13, 148, 136, 0.08);
  }
}

.file-input {
  position: absolute;
  width: 1px;
  height: 1px;
  opacity: 0;
  overflow: hidden;
  pointer-events: none;
}

.upload-placeholder {
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: var(--spacing-2xl);
  gap: var(--spacing-md);
}

.upload-icon {
  font-size: var(--font-size-3xl);
  opacity: 0.6;
}

.upload-text {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: var(--spacing-xs);
}

.upload-title {
  font-size: var(--font-size-base);
  font-weight: var(--font-weight-medium);
  color: var(--color-text-primary);
}

.upload-hint {
  font-size: var(--font-size-sm);
  color: var(--color-text-muted);
}

.upload-format {
  font-size: var(--font-size-xs);
  color: var(--color-text-subtle);
}

.upload-preview {
  position: relative;
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: var(--spacing-lg);
  cursor: default;
}

.preview-image {
  max-width: 100%;
  max-height: 300px;
  object-fit: contain;
  border-radius: var(--radius-md);
  box-shadow: var(--color-shadow);
}

.preview-overlay {
  position: absolute;
  top: var(--spacing-xl);
  right: var(--spacing-xl);
  opacity: 0;
  transition: opacity var(--transition-fast);
}

.upload-preview:hover .preview-overlay {
  opacity: 1;
}

.reupload-btn {
  background-color: rgba(15, 23, 42, 0.7);
  color: #ffffff;
  padding: var(--spacing-xs) var(--spacing-md);
  border-radius: var(--radius-sm);
  border: none;
  cursor: pointer;
  font-size: var(--font-size-sm);

  &:hover {
    background-color: rgba(15, 23, 42, 0.9);
  }
}

.preview-info {
  display: flex;
  gap: var(--spacing-md);
  margin-top: var(--spacing-md);
}

.file-name {
  font-size: var(--font-size-sm);
  color: var(--color-text-secondary);
  max-width: 200px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.file-size {
  font-size: var(--font-size-xs);
  color: var(--color-muted);
  font-family: var(--font-mono);
}
</style>
