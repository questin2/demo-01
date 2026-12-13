package com.example.cxr;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.mybatis.spring.annotation.MapperScan;

@SpringBootApplication
@MapperScan("com.example.cxr.mapper")
public class CxrApplication {

    public static void main(String[] args) {
        SpringApplication.run(CxrApplication.class, args);
    }

}
