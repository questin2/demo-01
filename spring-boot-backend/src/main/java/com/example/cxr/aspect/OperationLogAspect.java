package com.example.cxr.aspect;

import com.fasterxml.jackson.databind.ObjectMapper;
import jakarta.servlet.http.HttpServletRequest;
import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;
import org.aspectj.lang.annotation.Pointcut;
import org.aspectj.lang.reflect.MethodSignature;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;
import org.springframework.web.context.request.RequestContextHolder;
import org.springframework.web.context.request.ServletRequestAttributes;
import org.springframework.web.multipart.MultipartFile;

import java.util.HashMap;
import java.util.Map;

@Aspect
@Component
public class OperationLogAspect {

    private static final Logger logger = LoggerFactory.getLogger(OperationLogAspect.class);
    private final ObjectMapper objectMapper;

    public OperationLogAspect(ObjectMapper objectMapper) {
        this.objectMapper = objectMapper;
    }

    @Pointcut("execution(* com.example.cxr.controller.*.*(..))")
    public void controllerMethods() {}

    @Around("controllerMethods()")
    public Object logOperation(ProceedingJoinPoint joinPoint) throws Throwable {
        long startTime = System.currentTimeMillis();

        HttpServletRequest request = ((ServletRequestAttributes) RequestContextHolder.getRequestAttributes()).getRequest();
        String requestUri = request.getRequestURI();
        String requestMethod = request.getMethod();

        MethodSignature signature = (MethodSignature) joinPoint.getSignature();
        String className = signature.getDeclaringType().getSimpleName();
        String methodName = signature.getName();

        Map<String, Object> params = new HashMap<>();
        String[] paramNames = signature.getParameterNames();
        Object[] paramValues = joinPoint.getArgs();

        if (paramNames != null && paramValues != null) {
            for (int i = 0; i < paramNames.length; i++) {
                Object value = paramValues[i];
                if (value instanceof MultipartFile) {
                    params.put(paramNames[i], "MultipartFile: " + ((MultipartFile) value).getOriginalFilename());
                } else if (value instanceof HttpServletRequest) {
                    params.put(paramNames[i], "HttpServletRequest");
                } else {
                    try {
                        params.put(paramNames[i], value);
                    } catch (Exception e) {
                        params.put(paramNames[i], "Serializable failed");
                    }
                }
            }
        }

        logger.info("===== API Request =====");
        logger.info("URI: {} {}", requestMethod, requestUri);
        logger.info("Controller: {}.{}", className, methodName);
        try {
            logger.info("Params: {}", objectMapper.writeValueAsString(params));
        } catch (Exception e) {
            logger.info("Params: {}", params.toString());
        }

        Object result = null;
        String resultStr = null;
        Exception exception = null;

        try {
            result = joinPoint.proceed();
            try {
                resultStr = objectMapper.writeValueAsString(result);
            } catch (Exception e) {
                resultStr = "Result serializable failed";
            }
            return result;
        } catch (Exception e) {
            exception = e;
            throw e;
        } finally {
            long duration = System.currentTimeMillis() - startTime;

            logger.info("===== API Response =====");
            logger.info("URI: {} {}", requestMethod, requestUri);
            if (exception != null) {
                logger.error("Status: FAILED");
                logger.error("Exception: {}", exception.getMessage());
            } else {
                logger.info("Status: SUCCESS");
                logger.info("Duration: {}ms", duration);
                if (resultStr != null && resultStr.length() < 2000) {
                    logger.info("Result: {}", resultStr);
                } else {
                    logger.info("Result: (truncated)");
                }
            }
            logger.info("=======================");
        }
    }
}
