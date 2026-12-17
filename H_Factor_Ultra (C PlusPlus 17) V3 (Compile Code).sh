# کامپایل C++17 با بهینه‌سازی پردازنده و پشتیبانی OpenMP
g++ -O3 -march=native -fopenmp -Wall -Wextra -std=c++17 h_factor_ultra.cpp -o h_factor_ultra

# 1. اجرای تست‌های استاندارد (تا نیمه‌اول متوازن 66 رقمی)
./h_factor_ultra --test

# 2. اجرای بنچمارک کامل شامل نیمه‌اول متوازن 80 رقمی با Block Lanczos
./h_factor_ultra --test80

# 3. تجزیه یک نیمه‌اول متوازن 86 رقمی از خط فرمان
./h_factor_ultra "(10^42 + 61) * (10^42 + 169)"