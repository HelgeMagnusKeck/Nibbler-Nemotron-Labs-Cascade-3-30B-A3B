# tests/nh/ssd - the prompt path's chunked Mamba scan (mamba_ssd_rows) against the row scan (mamba_scan_rows_dt).
add_executable(nh_ssd_tests ssd_tests.cu)
target_link_libraries(nh_ssd_tests PRIVATE fp4_nh)
