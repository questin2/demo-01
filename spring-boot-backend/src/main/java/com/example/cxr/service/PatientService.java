package com.example.cxr.service;

import com.baomidou.mybatisplus.core.metadata.IPage;
import com.baomidou.mybatisplus.extension.service.IService;
import com.example.cxr.entity.Patient;

public interface PatientService extends IService<Patient> {

    Patient getByPatientId(String patientId);

    IPage<Patient> pageList(int page, int size, String keyword);
}
