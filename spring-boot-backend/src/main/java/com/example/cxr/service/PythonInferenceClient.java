package com.example.cxr.service;

import com.example.cxr.dto.DiagnosisResponse;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.http.*;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.util.LinkedMultiValueMap;
import org.springframework.util.MultiValueMap;
import org.springframework.web.client.RestTemplate;
import org.springframework.web.multipart.MultipartFile;

import java.io.IOException;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;

@Service
public class PythonInferenceClient {

    private final RestTemplate restTemplate;

    @Value("${python.inference.url:http://localhost:8000}")
    private String pythonBaseUrl;

    public PythonInferenceClient() {
        this.restTemplate = new RestTemplate();
    }

    public DiagnosisResponse callInference(MultipartFile file) throws IOException {
        String url = pythonBaseUrl + "/api/diagnosis/predict";

        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.MULTIPART_FORM_DATA);

        MultiValueMap<String, Object> body = new LinkedMultiValueMap<>();
        body.add("file", new ByteArrayResource(file.getBytes()) {
            @Override
            public String getFilename() {
                return file.getOriginalFilename();
            }
        });

        HttpEntity<MultiValueMap<String, Object>> request = new HttpEntity<>(body, headers);

        ResponseEntity<DiagnosisResponse> response = restTemplate.exchange(
                url,
                HttpMethod.POST,
                request,
                DiagnosisResponse.class
        );

        return response.getBody();
    }
}
