#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>

#include "def.h"
#include "matrix.h"

using namespace std;

RCBCSR_matrix matrix_condense(const CSR_matrix mtx, intT row_block_size, intT col_block_size) {
    RCBCSR_matrix rcbcsr_mtx;
    rcbcsr_mtx.rows = mtx.rows;
    rcbcsr_mtx.cols = mtx.cols;
    intT row_block_number = std::ceil((double)mtx.rows / row_block_size);
    rcbcsr_mtx.row_block_size = row_block_size;
    rcbcsr_mtx.col_block_size = col_block_size;
    rcbcsr_mtx.block_nnz = 0;
    rcbcsr_mtx.block_row_ptr.assign(row_block_number + 1, 0);
    rcbcsr_mtx.block_col_indices_ptr.assign(row_block_number + 1, 0); // initialize

    intT row_block_start = 0;
    for (int i = 0; i < mtx.rows; i += row_block_size) {
        intT row_block_end = row_block_start;
        intT row_start = i;
        intT row_end = std::min(i + row_block_size, mtx.rows);

        std::vector<intT> col_idx_cnt(mtx.cols, 0);
        std::vector<std::pair<intT, intT>> col_ori_con(mtx.cols, std::make_pair(-1, -1));

        intT col_condense_cnt = 0;
        for (; row_start < row_end; row_start++) {
            intT origin_row_id = mtx.origin_id.empty() ? row_start : mtx.origin_id[row_start];
            rcbcsr_mtx.origin_row_indices.push_back(origin_row_id);

            for (int j = mtx.row_ptr[row_start]; j < mtx.row_ptr[row_start + 1]; j++) {
                intT col = mtx.col_indices[j];
                if (col_idx_cnt[col] == 0) {
                    col_idx_cnt[col] = 1;
                }
            }
        }

        std::vector<intT> condesned_col_block_idx(mtx.cols, -1);
        intT col_block_cnt=0,last_col_idx=0;
        for (intT k = 0; k < mtx.cols; k++) {
            if (col_idx_cnt[k] != 0) {
                rcbcsr_mtx.origin_col_indices.push_back(k);
                condesned_col_block_idx[k] = col_condense_cnt++;
                col_block_cnt++;
                last_col_idx = k;
            }
        }
        while(col_block_cnt%col_block_size!=0){
            rcbcsr_mtx.origin_col_indices.push_back(last_col_idx);
            col_block_cnt++;
        }
        
        // Calculate correct offset
        rcbcsr_mtx.block_col_indices_ptr[i / row_block_size + 1] = rcbcsr_mtx.block_col_indices_ptr[i / row_block_size] + col_block_cnt;

        intT this_blocks_num = std::ceil((double)col_condense_cnt / col_block_size);
        std::vector<std::vector<double>> values_row_blocks(row_block_size, std::vector<double>(this_blocks_num * col_block_size, 0));

        for (row_start = i; row_start < row_end; row_start++) {
            for (int j = mtx.row_ptr[row_start]; j < mtx.row_ptr[row_start + 1]; j++) {
                intT col = mtx.col_indices[j];
                intT col_block = condesned_col_block_idx[col];
                if (col_block != -1) {
                    values_row_blocks[row_start - i][col_block] = mtx.values[j];
                }
            }
        }

        for (intT k = 0; k < this_blocks_num; k++) {
            for (intT j = 0; j < row_block_size; j++) {
                for (intT l = 0; l < col_block_size; l++) {
                    rcbcsr_mtx.values.push_back(values_row_blocks[j][k * col_block_size + l]);
                }
            }
        }

        // Update block_row_ptr and block_nnz
        rcbcsr_mtx.block_row_ptr[i / row_block_size + 1] = rcbcsr_mtx.block_row_ptr[i / row_block_size] + this_blocks_num;
        rcbcsr_mtx.block_nnz += this_blocks_num;
        row_block_end += this_blocks_num;
        row_block_start = row_block_end;
    }

    return rcbcsr_mtx;
}
