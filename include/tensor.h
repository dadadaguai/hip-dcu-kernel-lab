#pragma once

#include <vector>
#include <iostream>
#include <numeric>
#include <algorithm>

struct TensorShape {
    std::vector<int> dims;
    TensorShape() = default;
    TensorShape(std::initializer_list<int> il) : dims(il) {}
    int rank()    const { return (int)dims.size(); }
    int size()    const { if (dims.empty()) return 0; return std::accumulate(dims.begin(), dims.end(), 1, std::multiplies<int>()); }
    int  operator[](int i) const { return dims[i]; }
    int& operator[](int i)       { return dims[i]; }
    bool operator==(const TensorShape& o) const { return dims == o.dims; }
    bool operator!=(const TensorShape& o) const { return !(*this == o); }
};

inline std::ostream& operator<<(std::ostream& os, const TensorShape& s) {
    os << "(";
    for (size_t i = 0; i < s.dims.size(); ++i) {
        if (i) os << ", ";
        os << s.dims[i];
    }
    os << ")";
    return os;
}

template <typename T>
struct Tensor {
    TensorShape shape;
    std::vector<T> data;
    Tensor() = default;
    explicit Tensor(TensorShape s) : shape(s), data(s.size()) {}
    Tensor(std::initializer_list<int> il) : shape(il), data(shape.size()) {}
    int size() const { return shape.size(); }
    T* ptr() { return data.data(); }
    const T* ptr() const { return data.data(); }
    T& operator[](int i) { return data[i]; }
    const T& operator[](int i) const { return data[i]; }
    void reshape(const TensorShape& ns) {
        if (ns.size() != shape.size()) {
            std::cerr << "Error: reshape size mismatch\n"; return;
        }
        shape = ns;
    }
};
