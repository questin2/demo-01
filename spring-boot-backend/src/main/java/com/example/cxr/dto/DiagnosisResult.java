package com.example.cxr.dto;

import com.fasterxml.jackson.annotation.JsonProperty;

public class DiagnosisResult {

    private String label;
    private Double probability;
    private Double threshold;
    @JsonProperty("is_positive")
    private Boolean isPositive;
    @JsonProperty("risk_level")
    private String riskLevel;
    private String explanation;
    private String heatmap;

    public DiagnosisResult() {}

    public DiagnosisResult(String label, Double probability, Double threshold, Boolean isPositive) {
        this.label = label;
        this.probability = probability;
        this.threshold = threshold;
        this.isPositive = isPositive;
    }

    public String getLabel() { return label; }
    public void setLabel(String label) { this.label = label; }
    public Double getProbability() { return probability; }
    public void setProbability(Double probability) { this.probability = probability; }
    public Double getThreshold() { return threshold; }
    public void setThreshold(Double threshold) { this.threshold = threshold; }
    public Boolean getIsPositive() { return isPositive; }
    public void setIsPositive(Boolean isPositive) { this.isPositive = isPositive; }
    public String getRiskLevel() { return riskLevel; }
    public void setRiskLevel(String riskLevel) { this.riskLevel = riskLevel; }
    public String getExplanation() { return explanation; }
    public void setExplanation(String explanation) { this.explanation = explanation; }
    public String getHeatmap() { return heatmap; }
    public void setHeatmap(String heatmap) { this.heatmap = heatmap; }
}
