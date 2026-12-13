package com.example.cxr.dto;

import com.fasterxml.jackson.annotation.JsonProperty;

import java.util.List;
import java.util.Map;

public class DiagnosisResponse {

    private List<DiagnosisResult> results;
    @JsonProperty("positive_count")
    private Integer positiveCount;
    private String summary;
    @JsonProperty("image_quality")
    private Map<String, Object> imageQuality;
    @JsonProperty("fusion_type")
    private String fusionType;
    @JsonProperty("model_info")
    private Map<String, Object> modelInfo;
    private String disclaimer;
    private String recordId;

    public DiagnosisResponse() {}

    public DiagnosisResponse(List<DiagnosisResult> results, String disclaimer) {
        this.results = results;
        this.disclaimer = disclaimer;
    }

    public List<DiagnosisResult> getResults() { return results; }
    public void setResults(List<DiagnosisResult> results) { this.results = results; }
    public Integer getPositiveCount() { return positiveCount; }
    public void setPositiveCount(Integer positiveCount) { this.positiveCount = positiveCount; }
    public String getSummary() { return summary; }
    public void setSummary(String summary) { this.summary = summary; }
    public Map<String, Object> getImageQuality() { return imageQuality; }
    public void setImageQuality(Map<String, Object> imageQuality) { this.imageQuality = imageQuality; }
    public String getFusionType() { return fusionType; }
    public void setFusionType(String fusionType) { this.fusionType = fusionType; }
    public Map<String, Object> getModelInfo() { return modelInfo; }
    public void setModelInfo(Map<String, Object> modelInfo) { this.modelInfo = modelInfo; }
    public String getDisclaimer() { return disclaimer; }
    public void setDisclaimer(String disclaimer) { this.disclaimer = disclaimer; }
    public String getRecordId() { return recordId; }
    public void setRecordId(String recordId) { this.recordId = recordId; }
}
