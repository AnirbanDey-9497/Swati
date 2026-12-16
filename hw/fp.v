// Simplified floating-point units for area estimation (Nangate45 synthesis).
// Normal numbers only (no NaN/Inf/denormals), round toward zero. A full IEEE
// unit costs somewhat more; the same simplification is used for the systolic
// PE reference, so the RATIO of Swati's adders to the array is like-for-like.

// FP32 add: a + b
module fp32_add (input [31:0] a, input [31:0] b, output [31:0] y);
  wire sa = a[31], sb = b[31];
  wire [7:0] ea = a[30:23], eb = b[30:23];
  wire [23:0] ma = {|ea, a[22:0]}, mb = {|eb, b[22:0]};
  wire swap = (eb > ea) || ((eb == ea) && (mb > ma));
  wire s_big = swap ? sb : sa, s_sml = swap ? sa : sb;
  wire [7:0] e_big = swap ? eb : ea, e_sml = swap ? ea : eb;
  wire [23:0] m_big = swap ? mb : ma, m_sml = swap ? ma : mb;
  wire [7:0] d = e_big - e_sml;
  wire [26:0] m_sml_sh = (d > 8'd26) ? 27'd0 : ({m_sml, 3'b0} >> d);
  wire [27:0] sum = (s_big == s_sml) ? ({1'b0, m_big, 3'b0} + {1'b0, m_sml_sh})
                                      : ({1'b0, m_big, 3'b0} - {1'b0, m_sml_sh});
  // leading-zero count for normalization
  reg [4:0] lz; integer i;
  always @* begin
    lz = 5'd27;
    for (i = 0; i < 28; i = i + 1) if (sum[i]) lz = 5'd27 - i[4:0];
  end
  wire [27:0] norm = sum << lz;
  wire [8:0] e_out = {1'b0, e_big} + 9'd1 - {4'b0, lz};
  wire zero = (sum == 28'd0) || e_out[8];
  assign y = zero ? 32'd0 : {s_big, e_out[7:0], norm[26:4]};
endmodule

// BF16 x BF16 -> FP32 product
module bf16_mul (input [15:0] a, input [15:0] b, output [31:0] y);
  wire s = a[15] ^ b[15];
  wire [7:0] ea = a[14:7], eb = b[14:7];
  wire [7:0] ma = {|ea, a[6:0]}, mb = {|eb, b[6:0]};
  wire [15:0] p = ma * mb;
  wire top = p[15];
  wire [9:0] e = {2'b0, ea} + {2'b0, eb} - 10'd127 + {9'b0, top};
  wire [22:0] m = top ? {p[14:0], 8'b0} : {p[13:0], 9'b0};
  wire zero = (ea == 0) || (eb == 0) || e[9] || (e[8:0] == 0);
  assign y = zero ? 32'd0 : {s, e[7:0], m};
endmodule

// Systolic-array PE reference: one BF16 MAC with an FP32 accumulator register
module pe_mac (input clk, input [15:0] a, input [15:0] w, input [31:0] psum_in,
               output reg [31:0] psum_out, output reg [15:0] a_out);
  wire [31:0] p, s;
  bf16_mul m (.a(a), .b(w), .y(p));
  fp32_add ad (.a(p), .b(psum_in), .y(s));
  always @(posedge clk) begin psum_out <= s; a_out <= a; end
endmodule

// One Swati reduction lane: accumulate an incoming BF16 element into FP32
module swati_lane (input clk, input en, input [15:0] in_bf16, input [31:0] acc_in,
                   output reg [31:0] acc_out);
  wire [31:0] s;
  fp32_add ad (.a({in_bf16, 16'b0}), .b(acc_in), .y(s));
  always @(posedge clk) if (en) acc_out <= s;
endmodule
