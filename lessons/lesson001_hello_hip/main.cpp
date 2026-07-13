#include <iostream>

void hello_from_gpu();
void hello_from_cpu();

int main() {
    std::cout << "=== Lesson 001: Hello HIP ===\n\n";

    hello_from_cpu();
    hello_from_gpu();

    std::cout << "\n=== Done ===" << std::endl;
    return 0;
}
