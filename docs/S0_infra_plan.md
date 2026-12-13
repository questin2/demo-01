# S0 基础设施增量执行计划

## 任务 A：SVG sprite 公共符号库
- **操作**：创建文件 `G:\博客\myblog\source\_svg_sprite\icons.svg`
- **内容**：用户提供的完整 SVG sprite（5 个渐变 defs + 2 个 arrow marker + 8 个 20x20 icon symbols）
- **验证点**：
  - 文件存在
  - `<symbol>` 标签数量 = 8 个
  - `<linearGradient>` 数量 = 5 个
  - `<marker>` 数量 = 2 个

## 任务 B：custom.css 增量追加 5 类新组件
- **步骤 1**：读取 `G:\博客\myblog\source\css\custom.css` 全文，计算修改前字节数（UTF-8）
- **步骤 2**：在文件末尾追加 5 类样式：
  1. `.project-kpi` 项目 KPI 卡 5 列栅格 + 响应式断点
  2. `#article-container h1/h2/h3` 标题层级风格
  3. `#article-container pre/code` 代码段 Fira Code 字体
  4. `#article-container img[src$=".svg"]` SVG 图片响应式
- **验证点**：增量 ≤ 10,240 Bytes，5 类样式全部写入

## 执行顺序
1. 任务 A → 创建 icons.svg
2. 任务 B-1 → 读取 custom.css 记录原始字节数
3. 任务 B-2 → 追加样式
4. 验证 A + 验证 B
