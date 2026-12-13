package com.example.cxr.service.impl;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.core.metadata.IPage;
import com.baomidou.mybatisplus.extension.plugins.pagination.Page;
import com.baomidou.mybatisplus.extension.service.impl.ServiceImpl;
import com.example.cxr.entity.Patient;
import com.example.cxr.mapper.PatientMapper;
import com.example.cxr.service.PatientService;
import org.springframework.stereotype.Service;

@Service
public class PatientServiceImpl extends ServiceImpl<PatientMapper, Patient> implements PatientService {

    @Override
    public Patient getByPatientId(String patientId) {
        LambdaQueryWrapper<Patient> wrapper = new LambdaQueryWrapper<>();
        wrapper.eq(Patient::getPatientId, patientId);
        return baseMapper.selectOne(wrapper);
    }

    @Override
    public IPage<Patient> pageList(int page, int size, String keyword) {
        LambdaQueryWrapper<Patient> wrapper = new LambdaQueryWrapper<>();
        wrapper.orderByDesc(Patient::getCreatedAt);
        
        if (keyword != null && !keyword.trim().isEmpty()) {
            wrapper.like(Patient::getName, keyword)
                   .or()
                   .like(Patient::getPatientId, keyword);
        }

        return baseMapper.selectPage(new Page<>(page, size), wrapper);
    }
}
