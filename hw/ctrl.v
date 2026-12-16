// Swati control for one chip (N <= 8 peers, T = 2^LOGT tiles per All-Reduce).
//  * per-(sender, step) arrival counters -> tile id + round bit inferred from order
//  * per-(bank, slot) contribution counters; a slot completes when all N
//    contributions are in: N-1 from peers AND the chip's own tile
//    (the local tile can come out of the array before or after peer tiles)
//  * local tile sequencer (+ round bit), forward pointer, mode register
// A peer arrival and a local tile may land in the same cycle, even on the
// same slot; both are counted.
module swati_ctrl #(parameter N = 8, parameter T = 64, parameter LOGT = 6, parameter LOGN = 3)
 (input clk, input rst,
  input rx_valid, input [LOGN-1:0] rx_src, input [1:0] rx_step,
  input tile_out_valid,                       // local array produced a tile
  input [1:0] mode_in, input mode_we,
  output [LOGT-1:0] rx_tile, output rx_bank,  // where this cycle's arrival goes
  output [LOGT-1:0] seq_tile, output seq_bank,// where this cycle's local tile goes
  output reg rdone, output reg [LOGT:0] rdone_slot,   // slot completed by a peer arrival
  output reg ldone, output reg [LOGT:0] ldone_slot,   // slot completed by the local tile
  output [LOGT-1:0] fwd_ptr_out);
  reg [1:0] mode;
  reg [LOGT:0] rx_cnt [0:N*3-1];              // arrivals per (sender, step), with round bit
  reg [LOGN:0] contrib [0:2*T-1];             // contributions per (bank, slot), 0..N
  reg [LOGT:0] seq;                           // local tile sequencer (+ round bit)
  reg [LOGT-1:0] fwd_ptr;
  wire [5:0] idx = rx_src * 3 + rx_step;
  wire [LOGT:0] c = rx_cnt[idx];
  assign rx_tile = c[LOGT-1:0];
  assign rx_bank = c[LOGT];
  assign seq_tile = seq[LOGT-1:0];
  assign seq_bank = seq[LOGT];
  assign fwd_ptr_out = fwd_ptr;
  wire [LOGT:0] rslot = {rx_bank, rx_tile};
  wire [LOGT:0] lslot = {seq_bank, seq_tile};
  wire same = rx_valid && tile_out_valid && (rslot == lslot);
  wire [LOGN+1:0] r_new = contrib[rslot] + (same ? 2 : 1);
  wire [LOGN+1:0] l_new = contrib[lslot] + 1;
  integer k;
  always @(posedge clk) begin
    rdone <= 0; ldone <= 0;
    if (rst) begin
      mode <= 0; seq <= 0; fwd_ptr <= 0;
      for (k = 0; k < N*3; k = k + 1) rx_cnt[k] <= 0;
      for (k = 0; k < 2*T; k = k + 1) contrib[k] <= 0;
    end else begin
      if (mode_we) mode <= mode_in;
      if (rx_valid) begin
        rx_cnt[idx] <= c + 1;
        if (r_new == N) begin
          contrib[rslot] <= 0; rdone <= 1; rdone_slot <= rslot;
        end else
          contrib[rslot] <= r_new;
      end
      fwd_ptr <= fwd_ptr + ((rx_valid && r_new == N) ? 1 : 0)
                         + ((tile_out_valid && !same && l_new == N) ? 1 : 0);
      if (tile_out_valid) begin
        seq <= seq + 1;
        if (!same) begin
          if (l_new == N) begin
            contrib[lslot] <= 0; ldone <= 1; ldone_slot <= lslot;
          end else
            contrib[lslot] <= l_new;
        end
      end
    end
  end
endmodule
