#include <vector>

// CPU版本: Rainbow Table 哈希
void rainbow_table_cpu(unsigned int* hash, int n, int rounds) {
    for (int i = 0; i < n; i++) {
        for (int r = 0; r < rounds; r++) {
            hash[i] = (hash[i] * 31 + i) % 1000000007;
        }
    }
}
