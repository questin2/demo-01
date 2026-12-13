package com.example.cxr.controller;

import com.example.cxr.dto.ApiResponse;
import com.example.cxr.dto.DiagnosisResponse;
import com.example.cxr.exception.BusinessException;
import com.example.cxr.service.DiagnosisService;
import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

import java.io.IOException;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Set;

@RestController
@RequestMapping("/api")
public class DiagnosisController {

    private static final Set<String> ALLOWED_CONTENT_TYPES = new HashSet<>(Arrays.asList(
            "image/jpeg", "image/png"
    ));
    private static final long MAX_FILE_SIZE = 10 * 1024 * 1024; // 10 MB

    private final DiagnosisService diagnosisService;

    public DiagnosisController(DiagnosisService diagnosisService) {
        this.diagnosisService = diagnosisService;
    }

    @PostMapping("/diagnosis/predict")
    public ApiResponse<DiagnosisResponse> predict(
            @RequestParam("file") MultipartFile file,
            @RequestParam(value = "patientId", required = false) Long patientId
    ) throws IOException {
        validateFile(file);
        DiagnosisResponse response = diagnosisService.diagnose(file, patientId);
        return ApiResponse.success("诊断完成", response);
    }

    private void validateFile(MultipartFile file) {
        if (file.isEmpty()) {
            throw new BusinessException(400, "上传文件不能为空");
        }

        String contentType = file.getContentType();
        if (contentType == null || !ALLOWED_CONTENT_TYPES.contains(contentType)) {
            throw new BusinessException(400, "仅支持 JPEG/PNG 格式的图像文件");
        }

        if (file.getSize() > MAX_FILE_SIZE) {
            throw new BusinessException(400, "文件大小超过限制（最大 10MB）");
        }

        if (file.getOriginalFilename() == null || file.getOriginalFilename().isBlank()) {
            throw new BusinessException(400, "文件名不能为空");
        }

        // 验证文件扩展名
        String filename = file.getOriginalFilename().toLowerCase();
        if (!filename.endsWith(".jpg") && !filename.endsWith(".jpeg") && !filename.endsWith(".png")) {
            throw new BusinessException(400, "仅支持 .jpg、.jpeg、.png 格式的文件");
        }
    }

    @GetMapping("/health")
    public ApiResponse<String> health() {
        return ApiResponse.success("cxr-diagnosis-backend running");
    }
}
