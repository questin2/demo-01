package com.example.cxr.service.impl;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.core.metadata.IPage;
import com.baomidou.mybatisplus.extension.plugins.pagination.Page;
import com.baomidou.mybatisplus.extension.service.impl.ServiceImpl;
import com.example.cxr.entity.DiagnosisRecord;
import com.example.cxr.mapper.DiagnosisRecordMapper;
import com.example.cxr.service.DiagnosisRecordService;
import org.springframework.stereotype.Service;

@Service
public class DiagnosisRecordServiceImpl extends ServiceImpl<DiagnosisRecordMapper, DiagnosisRecord> implements DiagnosisRecordService {

    @Override
    public IPage<DiagnosisRecord> pageList(int page, int size, Long patientId, Integer status) {
        LambdaQueryWrapper<DiagnosisRecord> wrapper = new LambdaQueryWrapper<>();
        wrapper.orderByDesc(DiagnosisRecord::getCreatedAt);

        if (patientId != null) {
            wrapper.eq(DiagnosisRecord::getPatientId, patientId);
        }

        if (status != null) {
            wrapper.eq(DiagnosisRecord::getStatus, status);
        }

        return baseMapper.selectPage(new Page<>(page, size), wrapper);
    }

    @Override
    public DiagnosisRecord getByRecordId(String recordId) {
        LambdaQueryWrapper<DiagnosisRecord> wrapper = new LambdaQueryWrapper<>();
        wrapper.eq(DiagnosisRecord::getRecordId, recordId);
        return baseMapper.selectOne(wrapper);
    }
}
