package com.example.cxr.controller;

import com.baomidou.mybatisplus.core.metadata.IPage;
import com.example.cxr.dto.ApiResponse;
import com.example.cxr.entity.DiagnosisRecord;
import com.example.cxr.service.DiagnosisRecordService;
import org.springframework.web.bind.annotation.*;

@RestController
@RequestMapping("/api/records")
public class DiagnosisRecordController {

    private final DiagnosisRecordService diagnosisRecordService;

    public DiagnosisRecordController(DiagnosisRecordService diagnosisRecordService) {
        this.diagnosisRecordService = diagnosisRecordService;
    }

    @GetMapping("/page")
    public ApiResponse<IPage<DiagnosisRecord>> pageList(
            @RequestParam(defaultValue = "1") int page,
            @RequestParam(defaultValue = "10") int size,
            @RequestParam(required = false) Long patientId,
            @RequestParam(required = false) Integer status) {
        IPage<DiagnosisRecord> result = diagnosisRecordService.pageList(page, size, patientId, status);
        return ApiResponse.success("查询成功", result);
    }

    @GetMapping("/{id}")
    public ApiResponse<DiagnosisRecord> getById(@PathVariable Long id) {
        DiagnosisRecord record = diagnosisRecordService.getById(id);
        if (record == null) {
            return ApiResponse.error(404, "记录不存在");
        }
        return ApiResponse.success("查询成功", record);
    }

    @GetMapping("/search/{recordId}")
    public ApiResponse<DiagnosisRecord> getByRecordId(@PathVariable String recordId) {
        DiagnosisRecord record = diagnosisRecordService.getByRecordId(recordId);
        if (record == null) {
            return ApiResponse.error(404, "记录不存在");
        }
        return ApiResponse.success("查询成功", record);
    }

    @DeleteMapping("/{id}")
    public ApiResponse<Void> delete(@PathVariable Long id) {
        if (!diagnosisRecordService.removeById(id)) {
            return ApiResponse.error(404, "记录不存在");
        }
        return ApiResponse.success("删除成功", null);
    }
}
