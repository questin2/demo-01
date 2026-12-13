package com.example.cxr.service;

import com.example.cxr.dto.DiagnosisResponse;
import com.example.cxr.entity.DiagnosisRecord;
import com.fasterxml.jackson.databind.ObjectMapper;
import io.minio.MinioClient;
import io.minio.PutObjectArgs;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.data.redis.core.RedisTemplate;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.multipart.MultipartFile;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.UUID;
import java.util.concurrent.TimeUnit;

@Service
public class DiagnosisService {

    private static final String CACHE_PREFIX = "cxr:diagnosis:";
    private static final long CACHE_EXPIRE_HOURS = 24;
    private static final Logger logger = LoggerFactory.getLogger(DiagnosisService.class);

    private final PythonInferenceClient pythonInferenceClient;
    private final DiagnosisRecordService diagnosisRecordService;
    private final MinioClient minioClient;
    private final ObjectMapper objectMapper;
    private final RedisTemplate<String, Object> redisTemplate;

    @Value("${minio.bucket-name}")
    private String bucketName;

    public DiagnosisService(PythonInferenceClient pythonInferenceClient,
                           DiagnosisRecordService diagnosisRecordService,
                           MinioClient minioClient,
                           ObjectMapper objectMapper,
                           RedisTemplate<String, Object> redisTemplate) {
        this.pythonInferenceClient = pythonInferenceClient;
        this.diagnosisRecordService = diagnosisRecordService;
        this.minioClient = minioClient;
        this.objectMapper = objectMapper;
        this.redisTemplate = redisTemplate;
    }

    @Transactional(rollbackFor = Exception.class)
    public DiagnosisResponse diagnose(MultipartFile file, Long patientId) throws IOException {
        String imageHash = computeFileHash(file);
        String cacheKey = CACHE_PREFIX + imageHash;

        DiagnosisResponse cachedResponse = tryGetFromCache(cacheKey);
        if (cachedResponse != null) {
            return cachedResponse;
        }

        DiagnosisResponse response = pythonInferenceClient.callInference(file);

        trySaveToCache(cacheKey, response);

        String imagePath = saveImage(file);

        // 使用 Python 推理后端返回的 positive_count（含阈值逻辑和 no_finding 互斥规则）
        int positiveCount = response.getPositiveCount() != null
                ? response.getPositiveCount()
                : (int) response.getResults().stream()
                        .filter(r -> r.getIsPositive() != null && r.getIsPositive())
                        .count();

        DiagnosisRecord record = new DiagnosisRecord();
        record.setRecordId(UUID.randomUUID().toString().replace("-", "").substring(0, 16));
        record.setPatientId(patientId);
        record.setImagePath(imagePath);
        record.setImageHash(imageHash);
        record.setResultsJson(objectMapper.writeValueAsString(response.getResults()));
        record.setPositiveCount(positiveCount);
        record.setStatus(1);

        diagnosisRecordService.save(record);

        response.setRecordId(record.getRecordId());
        return response;
    }

    private DiagnosisResponse tryGetFromCache(String cacheKey) {
        try {
            Object cachedObj = redisTemplate.opsForValue().get(cacheKey);
            if (cachedObj != null) {
                return objectMapper.convertValue(cachedObj, DiagnosisResponse.class);
            }
        } catch (Exception e) {
            logger.warn("Redis cache read failed: {}", e.getMessage());
        }
        return null;
    }

    private void trySaveToCache(String cacheKey, DiagnosisResponse response) {
        try {
            redisTemplate.opsForValue().set(cacheKey, response, CACHE_EXPIRE_HOURS, TimeUnit.HOURS);
        } catch (Exception e) {
            logger.warn("Redis cache write failed: {}", e.getMessage());
        }
    }

    private String saveImage(MultipartFile file) throws IOException {
        String extension = getExtension(file.getOriginalFilename());
        String fileName = UUID.randomUUID().toString().replace("-", "") + extension;

        try {
            minioClient.putObject(PutObjectArgs.builder()
                    .bucket(bucketName)
                    .object(fileName)
                    .stream(file.getInputStream(), file.getSize(), -1)
                    .contentType(file.getContentType())
                    .build());
            return "minio://" + bucketName + "/" + fileName;
        } catch (Exception e) {
            logger.error("MinIO upload failed: {}", e.getMessage());
            throw new IOException("文件存储服务不可用", e);
        }
    }

    private String getExtension(String filename) {
        if (filename == null || !filename.contains(".")) {
            return ".bin";
        }
        return filename.substring(filename.lastIndexOf("."));
    }

    private String computeFileHash(MultipartFile file) throws IOException {
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            byte[] hashBytes = digest.digest(file.getBytes());
            StringBuilder hexString = new StringBuilder();
            for (byte b : hashBytes) {
                String hex = Integer.toHexString(0xff & b);
                if (hex.length() == 1) hexString.append('0');
                hexString.append(hex);
            }
            return hexString.toString();
        } catch (NoSuchAlgorithmException e) {
            throw new RuntimeException("SHA-256 algorithm not found", e);
        }
    }
}
