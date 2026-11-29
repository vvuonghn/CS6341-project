std_msgs/Header header

# True when a board quadrilateral is detected in the current frame; False when searching.
bool board_detected

# True when stabilized state is "Searching..." and downstream control should wait.
bool is_searching

# Temporally stabilized 9-character board state (e.g. "X...O...X") or "Searching...".
string current_state

# Instantaneous single-frame 9-character board state (e.g. "X...O...X") or "Searching...".
string observed_state
