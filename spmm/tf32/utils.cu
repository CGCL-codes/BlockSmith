#include <iostream>
#include <fstream>
#include <vector>
#include <sstream>
#include <cuda_runtime.h>
// #include "cusparse.h"
// #include <cusparse.h>
#include <omp.h>
#include "./config.h"
#include <algorithm>


#define CHECK_CUDA(func)                                                       \
{                                                                              \
    cudaError_t status = (func);                                               \
    if (status != cudaSuccess) {                                               \
        printf("CUDA API failed at line %d with error: %s (%d)\n",             \
               __LINE__, cudaGetErrorString(status), status);                  \
        return EXIT_FAILURE;                                                   \
    }                                                                          \
}

// #define CHECK_CUSPARSE(func)                                                   \
// {                                                                              \
//     cusparseStatus_t status = (func);                                          \
//     if (status != CUSPARSE_STATUS_SUCCESS) {                                   \
//         printf("CUSPARSE API failed at line %d with error: %d\n",              \
//                __LINE__, status);                                              \
//         return EXIT_FAILURE;                                                   \
//     }                                                                          \
// }



void sort_by_row_indices(std::vector<int>& row_indices, std::vector<int>& col_indices, std::vector<float>& values) {
    std::vector<size_t> indices(row_indices.size());
    for (size_t i = 0; i < indices.size(); ++i) {
        indices[i] = i;  // initialize indices 0,1,2,...
    }

    // sort by row_indices
    std::sort(indices.begin(), indices.end(), [&](size_t i, size_t j) {
        return row_indices[i] < row_indices[j];
    });

    // rearrange all vectors in the order of sorted
    std::vector<int> row_sorted(row_indices.size());
    std::vector<int> col_sorted(col_indices.size());
    std::vector<float> val_sorted(values.size());

    for (size_t i = 0; i < indices.size(); ++i) {
        row_sorted[i] = row_indices[indices[i]];
        col_sorted[i] = col_indices[indices[i]];
        val_sorted[i] = values[indices[i]];
    }

    // assign back to original vector
    row_indices = std::move(row_sorted);
    col_indices = std::move(col_sorted);
    values = std::move(val_sorted);
}



// read MTX file, get COO format A
void readMTXFile(const std::string &filename, 
                std::vector<int> &row_indices, 
                std::vector<int> &col_indices, 
                std::vector<float> &values, 
                int &M, int &K, int &nnz) {
    std::ifstream infile(filename);
    if (!infile.is_open()) {
        std::cerr << "Error opening file: " << filename << std::endl;
        exit(EXIT_FAILURE);
    }

    std::string line;
    // Skip header lines
    while (std::getline(infile, line)) {
        if (line[0] != '%') break;
    }

    std::istringstream iss(line);
    int rows, cols;
    iss >> rows >> cols >> nnz;

    M = rows;
    K = cols;

    row_indices.reserve(nnz);
    col_indices.reserve(nnz);
    values.reserve(nnz);

    // int row, col;
    // float value;
    while (std::getline(infile, line)) {
        std::istringstream iss(line);
        int row, col;
        float value = 1.0f;  // default value

        if (iss >> row >> col) {  
            if (!(iss >> value)) {  
                // if the third column does not exist, value is still 1.0f
            }
            row_indices.push_back(row - 1);
            col_indices.push_back(col - 1);
            values.push_back(value);
        }
    }

    // while (infile >> row >> col >> value) {
    //     row_indices.push_back(row-1);
    //     col_indices.push_back(col-1);
    //     values.push_back(value);
    // }

    infile.close();
}






std::vector<int> get_csr_offset(const std::vector<int> coo_row, int M, int K, int nnz){

    // initialize an M-length offset array, all elements are 0
    std::vector<int> offset(M + 1, 0);
    
    // count the number of non-zero elements in each row
    for (int i = 0; i < nnz; ++i) {
        offset[coo_row[i]+1]++;
    }
    
    // calculate the offset array, i.e., the starting position of each row
    for (int i = 1; i <= M; ++i) {
        offset[i] += offset[i - 1];
    }
    
    return offset;
}


// read MTX file, get COO format A
void readFile_get_RC_BCSR(const std::string &filename, 
                std::vector<int> &rc_block_offset, 
                std::vector<int> &rc_original_row_id, 
                std::vector<int> &rc_original_col_id, 
                std::vector<float> &rc_value, 
                int &rc_rows, int &rc_cols, int &rc_nnz,
                int &rc_window_count, int &rc_block_count) {
    std::ifstream infile(filename);
    if (!infile.is_open()) {
        std::cerr << "Error opening file: " << filename << std::endl;
        exit(EXIT_FAILURE);
    }

    std::string line;
    // **Step 1: skip comment lines**
    while (std::getline(infile, line)) {
        if (line.empty() || line[0] == '%') continue;  // skip empty lines and comment lines
        break;  // read the first line of data, exit the loop
    }

    // **Step 2: read the first line of data**
    int rows, cols, nnz, window_count, block_count;
    std::istringstream header_stream(line);
    if (!(header_stream >> rows >> cols >> nnz >> window_count >> block_count)) {
        std::cerr << "The format of the first line of data is incorrect!" << std::endl;
        return;
    }

    rc_rows = rows;
    rc_cols = cols;
    rc_nnz = nnz;
    rc_window_count = window_count;
    rc_block_count = block_count;

            // **Step 3: read the remaining data**

    rc_block_offset.reserve(window_count+1);
    rc_original_row_id.reserve(rows);
    rc_original_col_id.reserve(block_count*tile_K);
    rc_value.reserve(block_count*tile_M*tile_K);

    // use pointer array to manage the first three integer arrays
    std::vector<int>* int_lines[] = {&rc_block_offset, &rc_original_row_id, &rc_original_col_id};

    int lineIndex = 0;
    while (std::getline(infile, line)) {
        std::istringstream iss(line);
        if (lineIndex < 3) {
            int num;
            while (iss >> num) {  // read integers
                int_lines[lineIndex]->push_back(num);
            }
        } else {
            float num;
            while (iss >> num) {  // read floats
                rc_value.push_back(num);
            }
        }
        lineIndex++;
    }

    infile.close();
}

// pad vec to be a multiple of tile_M, for rc_original_row_id
void pad_vector(std::vector<int>& vec, int padding_value) {
    int remainder = vec.size() % tile_M;
    if (remainder != 0) {
        // int padding_value = M+1;  // use the last element to pad
        int padding_count = tile_M - remainder;
        vec.resize(vec.size() + padding_count, padding_value);
    }
}

void padding(std::vector<int>& vec, int m) {
    int remainder = vec.size() % m;
    int last_value = vec.back();
    if (remainder != 0) {
        // int padding_value = M+1;  // use the last element to pad
        int padding_count = m - remainder;
        vec.resize(vec.size() + padding_count, last_value);
    }
}



// check results
void all_close(float* array1, float* array2, size_t length, std::vector<size_t> &different_indices, float rtol=1e-3, float atol=1e-3) {  
    float tolerance;  
    // std::vector<size_t> different_indices;
    // different_indices.clear(); // clear the vector to prepare for storing new indices  
  
    for (size_t i = 0; i < length; i++) {  
        tolerance = atol + rtol * std::fabs(array2[i]);  
        if (std::fabs(array1[i] - array2[i]) > tolerance) {  
            different_indices.push_back(i); // add the index to the vector  
        }  
    } 

    if (different_indices.size() == 0){
        std::cout << "Results Check Passed !!! " << std::endl;  
    } else {
        // print the number of different elements  
        std::cout << "Number of different elements: " << different_indices.size() << std::endl;  
    
        // print the first ten different element positions (if exist)  
        size_t max_to_print = std::min(different_indices.size(), size_t(10));  
        for (size_t i = 0; i < max_to_print; i++) {  
            std::cout << "Index: " << different_indices[i] << ", Value: " << array1[different_indices[i]] << ' ' << array2[different_indices[i]]<< std::endl;  
        } 
        std::cout << std::endl; 
    }  
}


void spmm_csr_cpu(const std::vector<int>& A_offset,  // CSR offset array
              const std::vector<int>& A_col,     // CSR column indices array
              const std::vector<float>& A_value, // CSR non-zero values array (float)
              int M, int K, int N,               // Dimensions of A (MxK), B (KxN)
              const float* hB,              // Matrix B (KxN) (float)
              float* &hC_cpu) {           // Matrix C (MxN) result (float)

    // Parallelize the rows of matrix A (OpenMP)
    #pragma omp parallel for
    for (int i = 0; i < M; ++i) {
        // For each row i of matrix A
        int start = A_offset[i];        // Starting index of row i in CSR format
        int end = A_offset[i + 1];      // Ending index of row i in CSR format

        // Iterate through each non-zero element in row i of A
        for (int idx = start; idx < end; ++idx) {
            int col_idx = A_col[idx];   // Column index of the non-zero element in A
            float value = A_value[idx]; // Value of the non-zero element in A

            // Multiply this value with the corresponding row in B and accumulate in C
            for (int j = 0; j < N; ++j) {
                hC_cpu[i * N + j] += value * hB[col_idx * N + j];
            }
        }
    }
}

void separate_in_row(std::vector<int> rc_block_offset, // block offset store the offset of the first block in each row
    int BALANCE_SIZE,
    std::vector<int> &balance_offset, // store the starting offset of each warp loop (block offset)
    std::vector<int> &balance_offset_winptr,  // which balance_offset array starts a new row
    std::vector<int> &balance_new_to_old // which row the new block is in the original
){
        balance_offset_winptr.push_back(0);
        balance_offset.push_back(0);
        int global_idx = 0; // index of values, global in which block
        for(int i = 0; i < rc_block_offset.size() - 1;i++ ){ //i represents the row number
            
            int tmp = rc_block_offset[i+1] - rc_block_offset[i];    // the number of blocks in this row
            // std::cout << "block offset :" << tmp <<"\n";

            int count = 0; // the number of blocks in this row
            while(tmp > 0){
                int this_workload_size = tmp > BALANCE_SIZE ? BALANCE_SIZE : tmp;
                global_idx +=this_workload_size;
                balance_offset.push_back(global_idx);   // the starting offset of the next unit, is the size of this unit
                balance_new_to_old.push_back(i);        // which row the new block is in the original
                count++;
                tmp -= BALANCE_SIZE;
                // std::cout << "partition: " << this_workload_size << " count: " << count << " remain: " << tmp<<"\n";
            }
            // update the balance_offset_winptr of this row
            balance_offset_winptr.push_back(balance_offset_winptr[i] + count);
            // if(count >1){
            //                 std::cout << "total " <<  count << "parts in one row"<<"\n";
            // }




        }
        // std::cout  << " original block_offset: \n";
        // for(const int& out : rc_block_offset){
        //     std::cout << out << " ";
        // }
        // std::cout  << " balance_offset: \n";
        // for(const int& out : balance_offset){
        //     std::cout << out << " ";
        // }
        // std::cout  << " \n balance_offset_winptr: \n";
        // for(const int& out : balance_offset_winptr){
        //     std::cout << out << " ";
        // }
}