package com.example.cxr.controller;

import com.baomidou.mybatisplus.core.metadata.IPage;
import com.example.cxr.dto.ApiResponse;
import com.example.cxr.entity.Patient;
import com.example.cxr.service.PatientService;
import org.springframework.validation.annotation.Validated;
import org.springframework.web.bind.annotation.*;

import java.util.UUID;

@RestController
@RequestMapping("/api/patients")
@Validated
public class PatientController {

    private final PatientService patientService;

    public PatientController(PatientService patientService) {
        this.patientService = patientService;
    }

    @GetMapping("/page")
    public ApiResponse<IPage<Patient>> pageList(
            @RequestParam(defaultValue = "1") int page,
            @RequestParam(defaultValue = "10") int size,
            @RequestParam(required = false) String keyword) {
        IPage<Patient> result = patientService.pageList(page, size, keyword);
        return ApiResponse.success("查询成功", result);
    }

    @GetMapping("/{id}")
    public ApiResponse<Patient> getById(@PathVariable Long id) {
        Patient patient = patientService.getById(id);
        if (patient == null) {
            return ApiResponse.error(404, "患者不存在");
        }
        return ApiResponse.success("查询成功", patient);
    }

    @GetMapping("/search/{patientId}")
    public ApiResponse<Patient> getByPatientId(@PathVariable String patientId) {
        Patient patient = patientService.getByPatientId(patientId);
        if (patient == null) {
            return ApiResponse.error(404, "患者不存在");
        }
        return ApiResponse.success("查询成功", patient);
    }

    @PostMapping
    public ApiResponse<Patient> create(@RequestBody Patient patient) {
        if (patient.getPatientId() == null || patient.getPatientId().isEmpty()) {
            patient.setPatientId(UUID.randomUUID().toString().replace("-", "").substring(0, 16));
        }
        patientService.save(patient);
        return ApiResponse.success("创建成功", patient);
    }

    @PutMapping("/{id}")
    public ApiResponse<Patient> update(@PathVariable Long id, @RequestBody Patient patient) {
        Patient existing = patientService.getById(id);
        if (existing == null) {
            return ApiResponse.error(404, "患者不存在");
        }
        
        if (patient.getName() != null) existing.setName(patient.getName());
        if (patient.getGender() != null) existing.setGender(patient.getGender());
        if (patient.getAge() != null) existing.setAge(patient.getAge());
        if (patient.getPhone() != null) existing.setPhone(patient.getPhone());
        
        patientService.updateById(existing);
        return ApiResponse.success("更新成功", existing);
    }

    @DeleteMapping("/{id}")
    public ApiResponse<Void> delete(@PathVariable Long id) {
        if (!patientService.removeById(id)) {
            return ApiResponse.error(404, "患者不存在");
        }
        return ApiResponse.success("删除成功", null);
    }
}
