#include <iostream>
#include <vector>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <cstdio>
#include <cstdlib>

#include "def.h"
#include "matrix.h"

void COOtoCSR(COO_matrix& coo, CSR_matrix& csr) {
    csr.rows = coo.rows;
    csr.cols = coo.cols;
    csr.nnz = coo.nnz;

    // In-place sort by row and column
    auto sorted = coo.coo;
    std::sort(sorted.begin(), sorted.end(), 
        [](const COOElement& a, const COOElement& b) { 
            if (a.row != b.row) {
                return a.row < b.row;
            }
            return a.col < b.col;
        });

    // Pre-allocate memory
    csr.values.clear();
    csr.col_indices.clear();
    csr.values.reserve(csr.nnz);
    csr.col_indices.reserve(csr.nnz);
    csr.row_ptr.assign(csr.rows + 1, 0);


    if (sorted.empty()) return;

    // Single pass to fill data
    int current_row = 0;
    for (const auto& elem : sorted) {
        // Handle missing rows
        while (current_row < elem.row) {
            current_row++;
            csr.row_ptr[current_row] = csr.values.size();
        }
        // Fill element
        csr.values.push_back(elem.value);
        csr.col_indices.push_back(elem.col);
    }
    // Fill remaining rows
    while (current_row < csr.rows) {
        current_row++;
        csr.row_ptr[current_row] = csr.values.size();
    }
}

COO_matrix readMTX(const std::string& filename) {
    std::ifstream file(filename);
    if(!file.is_open()){
        std::cout << "Error opening file: " << filename << std::endl;
        exit(1);
    }
    std::string line;
    COO_matrix matrix;
    int start_flag=0;

    while (std::getline(file, line)) {
        if (line[0] == '%') continue; // Skip comments
        else if (start_flag==0){    // Read matrix size
            std::istringstream iss(line);
            start_flag=1;
            iss >> matrix.rows >> matrix.cols >> matrix.nnz;
            continue;
        }
        std::istringstream iss(line);
        int row, col;
        double value;
        int count = 0;
        // Count successful reads
        if (iss >> row) count++;
        if (iss >> col) count++;
        if (iss >> value) count++;
        if (count == 2) {
            value = 1;
        }
        COOElement elem = {row-1, col-1, value};
        matrix.coo.push_back(elem);
    }

    return matrix;
}

void save_to_mtx(const std::string& filename, const CSR_matrix& mtx) {
    FILE* file = fopen(filename.c_str(), "w");
    fprintf(file, "%%MatrixMarket matrix coordinate real general\n");
    fprintf(file, "%ld %ld %ld\n", mtx.rows, mtx.cols, mtx.nnz);
    for (intT i = 0; i < mtx.rows; ++i) {
        intT new_row_id = mtx.reorder_id.empty() ? i : mtx.reorder_id[i];
        for (intT j = mtx.row_ptr[new_row_id]; j < mtx.row_ptr[new_row_id + 1]; ++j) {
            fprintf(file, "%ld %ld %lf\n", i + 1, mtx.col_indices[j] + 1, mtx.values[j]);
        }
    }
}
