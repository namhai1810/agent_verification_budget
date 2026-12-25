# Một sample trong CBV-Bench Full-8

**Một sample là một bài lập trình với 8 cách chạy Skip/Verify.** Ta giữ nguyên
đề bài và workflow, thay đổi các quyết định gọi Teacher, rồi ghi lại kết quả
cuối và chi phí của từng nhánh.

## Ví dụ thật — LiveCodeBench/3788

Cho mảng số nguyên. Có thể xoá một số phần tử, rồi chọn một đoạn không rỗng
gồm các giá trị khác nhau để tổng lớn nhất. Ví dụ, với
`[1, 2, -1, -2, 1, 0, -1]` có thể chọn `[2, 1]` sau khi xoá, được tổng `3`.

~~~text
Đề bài → Planner → CP1 → Coder → CP2 → Reviewer → CP3 → Chấm code cuối
                   S/V            S/V               S/V
~~~

**S** (Skip) giữ artifact hiện tại. **V** (Verify) gọi Teacher kiểm tra và có thể
sửa artifact. Mỗi bước sau dùng kết quả của đúng nhánh đã chọn. Chẳng hạn,
Planner ban đầu đề xuất cửa sổ trượt. Khi Verify ở CP1, Teacher đổi sang cộng
các giá trị dương phân biệt và lấy phần tử lớn nhất nếu mảng có toàn số không
dương. Coder ở hai nhánh nhận hai plan khác nhau.

## Tám kết quả của cùng một bài

Mỗi ô ghi **kết quả chấm cuối · tổng Teacher tokens**. Trong mỗi hàng,
hành động ở CP2 và CP3 giữ nguyên. Ta chỉ đổi CP1 để đo tác dụng của Verify
trên cùng bài.

| CP2 / CP3 | Skip ở CP1 | Verify ở CP1 | Tác dụng khi thêm Verify ở CP1 |
|---|---|---|---|
| S / S | `SSS` · Fail · 0 | `VSS` · Pass · 5.336 | **Có ích** |
| S / V | `SSV` · Pass · 5.875 | `VSV` · Pass · 11.122 | Kết quả giữ nguyên |
| V / S | `SVS` · Pass · 5.400 | `VVS` · Fail · 10.775 | **Gây hại** |
| V / V | `SVV` · Pass · 10.960 | `VVV` · Pass · 16.575 | Kết quả giữ nguyên |

**Câu chốt cho slide.** Verify ở CP1 cứu bài khi CP2 và CP3 đều Skip. Khi CP2
đã Verify và CP3 Skip, thêm Verify ở CP1 lại làm bài đang Pass thành Fail.
Full-8 lưu cả hai kết quả cùng chi phí, nên ta có thể nghiên cứu **nên Verify
ở đâu trong cả workflow**, dưới giới hạn token.

Trong dataset, mỗi task có **7 trạng thái trước quyết định** và **8 kết quả
cuối**. Controller quan sát đề bài, artifact hiện tại, lịch sử đã xảy ra và
budget còn lại. Pass/Fail và chi phí của các nhánh chưa đi là dữ liệu offline
dùng để huấn luyện và phân tích.

Nguồn đối chiếu [bảng trajectory](../results/darc_qwen38_full30_extra_gpu0/tables/trajectory_comparison.csv)
và [checkpoint của LiveCodeBench/3788](../results/darc_qwen38_full30_extra_gpu0/task_checkpoints/a14d8d4a1c7ac7c8.json).
