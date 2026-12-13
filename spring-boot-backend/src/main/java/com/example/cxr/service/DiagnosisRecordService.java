package com.example.cxr.service;

import com.baomidou.mybatisplus.core.metadata.IPage;
import com.baomidou.mybatisplus.extension.service.IService;
import com.example.cxr.entity.DiagnosisRecord;

public interface DiagnosisRecordService extends IService<DiagnosisRecord> {

    IPage<DiagnosisRecord> pageList(int page, int size, Long patientId, Integer status);

    DiagnosisRecord getByRecordId(String recordId);
}
