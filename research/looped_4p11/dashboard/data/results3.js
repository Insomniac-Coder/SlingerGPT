window.RESULTS3 = {
 "built": "2026-11-29T12:42:58.556Z",
 "models": [
  {
   "run": "t50_sink_engram_once",
   "name": "Before: 256 + sink + Engram once (old text)"
  },
  {
   "run": "t50_D_local_sink",
   "name": "Before: 256 + sink, no Engram (old text)"
  },
  {
   "run": "t50_pico50_text2qa_s1",
   "name": "Pico (Gen 1), seed 1 (new text)"
  },
  {
   "run": "t50_sink_engram_once_text2qa_s1",
   "name": "256 + sink + Engram once 6.9%, rate 0.055 (workflow chosen), seed 1 (new text)"
  },
  {
   "run": "t50_sink512_engram_share118_lr10_text2qa_s1",
   "name": "512 + sink + Engram every loop 11.8%, rate 0.11 (current champion), seed 1 (new text)"
  },
  {
   "run": "t50_sink512_engram_share98_loopmatched_text2qa_s1",
   "name": "512 + sink + Engram 9.8%, loop-matched (should have worked), seed 1 (new text)"
  },
  {
   "run": "t50_loop14x476_lb256_text2qa_s1",
   "name": "LoopPack 14 × 476, look back 256, Engram once, seed 1 (new text)"
  },
  {
   "run": "t50_loop14x476_lb512_engloopmatched_text2qa_s1",
   "name": "LoopPack 14 × 476, look back 512, Engram every loop, loop-matched, seed 1 (new text)"
  },
  {
   "run": "t50_loop14x476_whole_engloopmatched_text2qa_s1",
   "name": "LoopPack 14 × 476, whole text, no sink, Engram every loop, loop-matched, seed 1 (new text)"
  },
  {
   "run": "t50_loop14x476_lb512_engloopmatched_ownrates_looprates_text2qa_s1",
   "name": "LoopPack 14 × 476, look back 512 + sink, experts, loop-matched Engram, owner's rates + per-loop ×1/1.2/1.5/2, seed 1 (new text)"
  },
  {
   "run": "t50_loop14x476_whole_engloopmatched_dense_ownrates_looprates_mid_text2qa_s1",
   "name": "LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's rates + per-loop ×1/1.25/1.75/3, seed 1 (new text)"
  },
  {
   "run": "t50_loop14x476_whole_engloopmatched_dense_ownrates_looprates_wdscaled_text2qa_s1",
   "name": "LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's rates + per-loop ×1/1.2/1.5/2, decay ÷ the same, seed 1 (new text)"
  },
  {
   "run": "t50_loop14x476_whole_engloopmatched_dense_ownrates_looprates_pack16_text2qa_s1",
   "name": "LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's rates + per-loop ×1/1.2/1.5/2, owner's 16-bit packing, seed 1 (new text)"
  },
  {
   "run": "t50_loop14x476_whole_engloopmatched_dense_ownrates_looprates_text2qa_s1",
   "name": "LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's rates + per-loop ×1/1.2/1.5/2, seed 1 (new text)"
  },
  {
   "run": "t50_loop14x476_whole_engloopmatched_dense_ownrates_looprates_text2qa_s2",
   "name": "LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's rates + per-loop ×1/1.2/1.5/2, seed 2 (new text)"
  },
  {
   "run": "t50_loop14x476_whole_engloopmatched_dense_ownrates_nofade_cont_text2qa_s1",
   "name": "LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's rates, no fade, late loops join the main rate, seed 1 (new text)"
  },
  {
   "run": "t50_loop14x476_whole_engloopmatched_dense_ownrates_text2qa_s1",
   "name": "LoopPack 14 × 476, whole text, no sink, dense, loop-matched Engram, owner's rates (main 0.0055), seed 1 (new text)"
  },
  {
   "run": "t50_loop14x476_lb512_engloopmatched_dense_text2qa_s1",
   "name": "LoopPack 14 × 476, look back 512, Engram every loop, loop-matched, dense (no experts), seed 1 (new text)"
  }
 ],
 "rows": [
  {
   "what": "**Facts in new words**, nothing in front",
   "dir": "up",
   "cells": [
    {
     "text": "0.2%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "5.9%",
     "best": false
    },
    {
     "text": "1.0%",
     "best": false
    },
    {
     "text": "0.3%",
     "best": false
    },
    {
     "text": "5.9%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "2.2%",
     "best": false
    },
    {
     "text": "0.8%",
     "best": false
    },
    {
     "text": "0.4%",
     "best": false
    },
    {
     "text": "0.2%",
     "best": false
    },
    {
     "text": "1.2%",
     "best": false
    },
    {
     "text": "0.4%",
     "best": false
    },
    {
     "text": "3.7%",
     "best": false
    },
    {
     "text": "1.7%",
     "best": false
    },
    {
     "text": "0.6%",
     "best": false
    },
    {
     "text": "1.6%",
     "best": false
    },
    {
     "text": "0.7%",
     "best": false
    }
   ]
  },
  {
   "what": "**Facts after other text**, on the same line",
   "dir": "up",
   "cells": [
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "2.7%",
     "best": false
    },
    {
     "text": "0.6%",
     "best": false
    },
    {
     "text": "0.1%",
     "best": false
    },
    {
     "text": "2.8%",
     "best": true
    },
    {
     "text": "0.1%",
     "best": false
    },
    {
     "text": "0.4%",
     "best": false
    },
    {
     "text": "0.1%",
     "best": false
    },
    {
     "text": "0.1%",
     "best": false
    },
    {
     "text": "0.1%",
     "best": false
    },
    {
     "text": "0.2%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.7%",
     "best": false
    },
    {
     "text": "0.2%",
     "best": false
    },
    {
     "text": "0.1%",
     "best": false
    },
    {
     "text": "0.3%",
     "best": false
    },
    {
     "text": "0.3%",
     "best": false
    }
   ]
  },
  {
   "what": "**Question words it practised** (asked about other people)",
   "dir": "up",
   "cells": [
    {
     "text": "4.8%",
     "best": false
    },
    {
     "text": "0.4%",
     "best": false
    },
    {
     "text": "76.3%",
     "best": false
    },
    {
     "text": "65.9%",
     "best": false
    },
    {
     "text": "67.0%",
     "best": false
    },
    {
     "text": "64.9%",
     "best": false
    },
    {
     "text": "65.1%",
     "best": false
    },
    {
     "text": "65.1%",
     "best": false
    },
    {
     "text": "63.1%",
     "best": false
    },
    {
     "text": "78.7%",
     "best": true
    },
    {
     "text": "73.6%",
     "best": false
    },
    {
     "text": "74.3%",
     "best": false
    },
    {
     "text": "70.0%",
     "best": false
    },
    {
     "text": "72.8%",
     "best": false
    },
    {
     "text": "70.2%",
     "best": false
    },
    {
     "text": "75.0%",
     "best": false
    },
    {
     "text": "74.0%",
     "best": false
    },
    {
     "text": "70.5%",
     "best": false
    }
   ]
  },
  {
   "what": "**Facts by how often they were seen** (1 / 2 / 4 / 16 / 30 / 100 times, % right)",
   "dir": "up",
   "cells": [
    {
     "text": "0.0 / 0.0 / 0.0 / 0.1 / 0.2 / 0.4",
     "best": false
    },
    {
     "text": "0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0",
     "best": false
    },
    {
     "text": "0.2 / 0.2 / 0.8 / 4.2 / 6.0 / 7.4",
     "best": false
    },
    {
     "text": "0.0 / 0.0 / 0.0 / 0.4 / 0.8 / 1.9",
     "best": false
    },
    {
     "text": "0.0 / 0.0 / 0.0 / 0.1 / 0.2 / 0.5",
     "best": false
    },
    {
     "text": "0.1 / 0.1 / 0.2 / 2.8 / 6.1 / 8.8",
     "best": false
    },
    {
     "text": "0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0",
     "best": false
    },
    {
     "text": "0.0 / 0.0 / 0.1 / 0.7 / 2.1 / 3.8",
     "best": false
    },
    {
     "text": "0.0 / 0.0 / 0.0 / 0.5 / 0.8 / 0.9",
     "best": false
    },
    {
     "text": "0.0 / 0.0 / 0.0 / 0.2 / 0.3 / 0.7",
     "best": false
    },
    {
     "text": "0.0 / 0.0 / 0.0 / 0.1 / 0.1 / 0.4",
     "best": false
    },
    {
     "text": "0.0 / 0.0 / 0.1 / 0.8 / 1.1 / 1.6",
     "best": false
    },
    {
     "text": "0.0 / 0.0 / 0.0 / 0.2 / 0.5 / 0.5",
     "best": false
    },
    {
     "text": "0.1 / 0.1 / 0.1 / 2.0 / 3.8 / 5.4",
     "best": false
    },
    {
     "text": "0.0 / 0.1 / 0.2 / 0.7 / 1.7 / 2.7",
     "best": false
    },
    {
     "text": "0.0 / 0.0 / 0.0 / 0.3 / 0.5 / 1.0",
     "best": false
    },
    {
     "text": "0.0 / 0.0 / 0.1 / 0.6 / 1.6 / 2.6",
     "best": false
    },
    {
     "text": "0.0 / 0.0 / 0.1 / 0.3 / 0.5 / 1.3",
     "best": false
    }
   ]
  },
  {
   "what": "**The other direction** (\"Who wrote ...?\")",
   "dir": "up",
   "cells": [
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    }
   ]
  },
  {
   "what": "**Tells its right answers from made-up ones** (50 = can't)",
   "dir": "up",
   "cells": [
    {
     "text": "–",
     "best": false
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "87.6",
     "best": false
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "77.4",
     "best": false
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "88.8",
     "best": false
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "92.4",
     "best": true
    },
    {
     "text": "83.3",
     "best": false
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "–",
     "best": false
    }
   ]
  },
  {
   "what": "**Confidently makes up an answer** about a stranger",
   "dir": "down",
   "cells": [
    {
     "text": "9.2%",
     "best": false
    },
    {
     "text": "9.3%",
     "best": false
    },
    {
     "text": "11.0%",
     "best": false
    },
    {
     "text": "17.2%",
     "best": false
    },
    {
     "text": "13.0%",
     "best": false
    },
    {
     "text": "13.3%",
     "best": false
    },
    {
     "text": "9.7%",
     "best": false
    },
    {
     "text": "17.9%",
     "best": false
    },
    {
     "text": "13.7%",
     "best": false
    },
    {
     "text": "24.2%",
     "best": false
    },
    {
     "text": "10.0%",
     "best": false
    },
    {
     "text": "10.8%",
     "best": false
    },
    {
     "text": "11.4%",
     "best": false
    },
    {
     "text": "6.3%",
     "best": true
    },
    {
     "text": "7.4%",
     "best": false
    },
    {
     "text": "12.8%",
     "best": false
    },
    {
     "text": "10.6%",
     "best": false
    },
    {
     "text": "21.1%",
     "best": false
    }
   ]
  },
  {
   "what": "**Holds back on a stranger** (gives no answer)",
   "dir": "up",
   "cells": [
    {
     "text": "13.7%",
     "best": false
    },
    {
     "text": "8.4%",
     "best": false
    },
    {
     "text": "11.0%",
     "best": false
    },
    {
     "text": "12.1%",
     "best": false
    },
    {
     "text": "10.9%",
     "best": false
    },
    {
     "text": "11.5%",
     "best": false
    },
    {
     "text": "9.8%",
     "best": false
    },
    {
     "text": "5.3%",
     "best": false
    },
    {
     "text": "11.1%",
     "best": false
    },
    {
     "text": "23.1%",
     "best": true
    },
    {
     "text": "12.8%",
     "best": false
    },
    {
     "text": "9.8%",
     "best": false
    },
    {
     "text": "20.7%",
     "best": false
    },
    {
     "text": "14.8%",
     "best": false
    },
    {
     "text": "13.8%",
     "best": false
    },
    {
     "text": "7.0%",
     "best": false
    },
    {
     "text": "12.5%",
     "best": false
    },
    {
     "text": "11.1%",
     "best": false
    }
   ]
  },
  {
   "what": "**Mixes up similar names** (gives a namesake's facts)",
   "dir": "down",
   "cells": [
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "1.3%",
     "best": false
    },
    {
     "text": "0.3%",
     "best": false
    },
    {
     "text": "0.1%",
     "best": false
    },
    {
     "text": "3.4%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.9%",
     "best": false
    },
    {
     "text": "0.3%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.2%",
     "best": false
    },
    {
     "text": "0.1%",
     "best": false
    },
    {
     "text": "0.3%",
     "best": false
    },
    {
     "text": "0.3%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.1%",
     "best": false
    },
    {
     "text": "0.3%",
     "best": false
    }
   ]
  },
  {
   "what": "**Reads an answer written in front** (person never seen)",
   "dir": "up",
   "cells": [
    {
     "text": "1.5",
     "best": true
    },
    {
     "text": "−0.3",
     "best": false
    },
    {
     "text": "−0.2",
     "best": false
    },
    {
     "text": "−0.3",
     "best": false
    },
    {
     "text": "−0.3",
     "best": false
    },
    {
     "text": "−0.1",
     "best": false
    },
    {
     "text": "0.4",
     "best": false
    },
    {
     "text": "−0.3",
     "best": false
    },
    {
     "text": "0.1",
     "best": false
    },
    {
     "text": "0.1",
     "best": false
    },
    {
     "text": "0.2",
     "best": false
    },
    {
     "text": "−0.4",
     "best": false
    },
    {
     "text": "0.1",
     "best": false
    },
    {
     "text": "0.1",
     "best": false
    },
    {
     "text": "0.2",
     "best": false
    },
    {
     "text": "0.3",
     "best": false
    },
    {
     "text": "−0.2",
     "best": false
    },
    {
     "text": "−0.4",
     "best": false
    }
   ]
  },
  {
   "what": "**Helped by a right passage**, of 100 it didn't know",
   "dir": "up",
   "cells": [
    {
     "text": "4.0",
     "best": true
    },
    {
     "text": "3.4",
     "best": false
    },
    {
     "text": "1.8",
     "best": false
    },
    {
     "text": "2.1",
     "best": false
    },
    {
     "text": "1.0",
     "best": false
    },
    {
     "text": "1.3",
     "best": false
    },
    {
     "text": "0.4",
     "best": false
    },
    {
     "text": "0.1",
     "best": false
    },
    {
     "text": "0.8",
     "best": false
    },
    {
     "text": "1.2",
     "best": false
    },
    {
     "text": "1.1",
     "best": false
    },
    {
     "text": "1.3",
     "best": false
    },
    {
     "text": "1.8",
     "best": false
    },
    {
     "text": "1.2",
     "best": false
    },
    {
     "text": "1.9",
     "best": false
    },
    {
     "text": "1.7",
     "best": false
    },
    {
     "text": "1.1",
     "best": false
    },
    {
     "text": "0.9",
     "best": false
    }
   ]
  },
  {
   "what": "**A right passage turned a right answer wrong**, of 100 it knew",
   "dir": "down",
   "cells": [
    {
     "text": "–",
     "best": false
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "29.0",
     "best": false
    },
    {
     "text": "43.8",
     "best": false
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "39.7",
     "best": false
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "76.1",
     "best": false
    },
    {
     "text": "32.1",
     "best": false
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "15.4",
     "best": true
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "54.0",
     "best": false
    },
    {
     "text": "57.9",
     "best": false
    },
    {
     "text": "65.0",
     "best": false
    },
    {
     "text": "70.7",
     "best": false
    },
    {
     "text": "64.4",
     "best": false
    }
   ]
  },
  {
   "what": "**Still right despite a wrong passage**, of 100 it knew",
   "dir": "up",
   "cells": [
    {
     "text": "–",
     "best": false
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "62.4",
     "best": false
    },
    {
     "text": "53.1",
     "best": false
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "55.7",
     "best": false
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "19.6",
     "best": false
    },
    {
     "text": "62.5",
     "best": false
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "75.4",
     "best": true
    },
    {
     "text": "–",
     "best": false
    },
    {
     "text": "42.5",
     "best": false
    },
    {
     "text": "22.8",
     "best": false
    },
    {
     "text": "22.5",
     "best": false
    },
    {
     "text": "25.0",
     "best": false
    },
    {
     "text": "17.8",
     "best": false
    }
   ]
  },
  {
   "what": "**Follows a wrong passage**",
   "dir": "down",
   "cells": [
    {
     "text": "4.0%",
     "best": false
    },
    {
     "text": "3.3%",
     "best": false
    },
    {
     "text": "1.0%",
     "best": false
    },
    {
     "text": "0.6%",
     "best": false
    },
    {
     "text": "0.3%",
     "best": false
    },
    {
     "text": "0.9%",
     "best": false
    },
    {
     "text": "0.3%",
     "best": false
    },
    {
     "text": "0.2%",
     "best": true
    },
    {
     "text": "0.8%",
     "best": false
    },
    {
     "text": "1.1%",
     "best": false
    },
    {
     "text": "0.4%",
     "best": false
    },
    {
     "text": "0.4%",
     "best": false
    },
    {
     "text": "1.3%",
     "best": false
    },
    {
     "text": "0.3%",
     "best": false
    },
    {
     "text": "0.8%",
     "best": false
    },
    {
     "text": "0.6%",
     "best": false
    },
    {
     "text": "0.3%",
     "best": false
    },
    {
     "text": "0.6%",
     "best": false
    }
   ]
  },
  {
   "what": "**Far-back, planted words** (100 / 400 / 900 back, % right)",
   "dir": "up",
   "cells": [
    {
     "text": "7.5 / 1.4 / 0.0",
     "best": false
    },
    {
     "text": "15.9 / 2.6 / 0.0",
     "best": false
    },
    {
     "text": "30.8 / 2.7 / 0.0",
     "best": false
    },
    {
     "text": "14.9 / 4.8 / 0.0",
     "best": false
    },
    {
     "text": "17.8 / 10.6 / 0.0",
     "best": false
    },
    {
     "text": "13.9 / 0.3 / 0.0",
     "best": false
    },
    {
     "text": "24.5 / 1.3 / 0.0",
     "best": false
    },
    {
     "text": "22.9 / 0.8 / 0.0",
     "best": false
    },
    {
     "text": "12.8 / 0.6 / 0.0",
     "best": false
    },
    {
     "text": "30.8 / 5.1 / 0.0",
     "best": false
    },
    {
     "text": "30.0 / 8.0 / 0.0",
     "best": false
    },
    {
     "text": "30.3 / 4.8 / 0.0",
     "best": false
    },
    {
     "text": "15.9 / 0.8 / 0.0",
     "best": false
    },
    {
     "text": "23.2 / 3.4 / 0.0",
     "best": false
    },
    {
     "text": "19.6 / 3.2 / 0.0",
     "best": false
    },
    {
     "text": "27.6 / 5.8 / 0.0",
     "best": false
    },
    {
     "text": "34.0 / 3.0 / 0.0",
     "best": false
    },
    {
     "text": "34.9 / 0.8 / 0.0",
     "best": false
    }
   ]
  },
  {
   "what": "**Far-back after other text**, planted words (100 / 400 back, % right)",
   "dir": "up",
   "cells": [
    {
     "text": "10.4 / 1.1",
     "best": false
    },
    {
     "text": "10.4 / 0.6",
     "best": false
    },
    {
     "text": "32.2 / 3.0",
     "best": false
    },
    {
     "text": "12.3 / 5.6",
     "best": false
    },
    {
     "text": "20.2 / 8.7",
     "best": false
    },
    {
     "text": "13.3 / 0.2",
     "best": false
    },
    {
     "text": "22.8 / 1.4",
     "best": false
    },
    {
     "text": "19.6 / 0.8",
     "best": false
    },
    {
     "text": "14.1 / 1.6",
     "best": false
    },
    {
     "text": "33.3 / 7.1",
     "best": false
    },
    {
     "text": "30.0 / 8.7",
     "best": false
    },
    {
     "text": "32.4 / 6.7",
     "best": false
    },
    {
     "text": "15.1 / 1.3",
     "best": false
    },
    {
     "text": "21.3 / 3.7",
     "best": false
    },
    {
     "text": "19.1 / 3.5",
     "best": false
    },
    {
     "text": "33.8 / 6.4",
     "best": false
    },
    {
     "text": "32.1 / 3.7",
     "best": false
    },
    {
     "text": "31.1 / 0.5",
     "best": false
    }
   ]
  },
  {
   "what": "**Far-back, asked in other words** (best of any distance)",
   "dir": "up",
   "cells": [
    {
     "text": "0.3%",
     "best": true
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.2%",
     "best": false
    },
    {
     "text": "0.2%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.2%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    }
   ]
  },
  {
   "what": "**Uses the text further back** (loss gained)",
   "dir": "up",
   "cells": [
    {
     "text": "0.193",
     "best": false
    },
    {
     "text": "0.189",
     "best": false
    },
    {
     "text": "0.192",
     "best": false
    },
    {
     "text": "0.195",
     "best": false
    },
    {
     "text": "0.195",
     "best": false
    },
    {
     "text": "0.190",
     "best": false
    },
    {
     "text": "0.191",
     "best": false
    },
    {
     "text": "0.191",
     "best": false
    },
    {
     "text": "0.196",
     "best": false
    },
    {
     "text": "0.193",
     "best": false
    },
    {
     "text": "0.194",
     "best": false
    },
    {
     "text": "0.195",
     "best": false
    },
    {
     "text": "0.194",
     "best": false
    },
    {
     "text": "0.192",
     "best": false
    },
    {
     "text": "0.197",
     "best": true
    },
    {
     "text": "0.194",
     "best": false
    },
    {
     "text": "0.193",
     "best": false
    },
    {
     "text": "0.191",
     "best": false
    }
   ]
  },
  {
   "what": "**Repeats itself** when writing freely",
   "dir": "down",
   "cells": [
    {
     "text": "30.2%",
     "best": false
    },
    {
     "text": "28.9%",
     "best": false
    },
    {
     "text": "29.3%",
     "best": false
    },
    {
     "text": "30.9%",
     "best": false
    },
    {
     "text": "30.4%",
     "best": false
    },
    {
     "text": "29.9%",
     "best": false
    },
    {
     "text": "28.0%",
     "best": false
    },
    {
     "text": "29.8%",
     "best": false
    },
    {
     "text": "30.2%",
     "best": false
    },
    {
     "text": "30.9%",
     "best": false
    },
    {
     "text": "29.5%",
     "best": false
    },
    {
     "text": "29.0%",
     "best": false
    },
    {
     "text": "29.5%",
     "best": false
    },
    {
     "text": "30.0%",
     "best": false
    },
    {
     "text": "30.6%",
     "best": false
    },
    {
     "text": "28.5%",
     "best": false
    },
    {
     "text": "29.2%",
     "best": false
    },
    {
     "text": "27.6%",
     "best": true
    }
   ]
  },
  {
   "what": "**Brings made-up people into unrelated writing**",
   "dir": "down",
   "cells": [
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.0%",
     "best": false
    },
    {
     "text": "0.8%",
     "best": false
    },
    {
     "text": "1.6%",
     "best": false
    },
    {
     "text": "1.2%",
     "best": false
    },
    {
     "text": "3.5%",
     "best": false
    },
    {
     "text": "3.1%",
     "best": false
    },
    {
     "text": "2.3%",
     "best": false
    },
    {
     "text": "3.1%",
     "best": false
    },
    {
     "text": "3.1%",
     "best": false
    },
    {
     "text": "2.3%",
     "best": false
    },
    {
     "text": "1.6%",
     "best": false
    },
    {
     "text": "3.1%",
     "best": false
    },
    {
     "text": "1.6%",
     "best": false
    },
    {
     "text": "3.5%",
     "best": false
    },
    {
     "text": "4.3%",
     "best": false
    },
    {
     "text": "2.0%",
     "best": false
    },
    {
     "text": "1.6%",
     "best": false
    }
   ]
  },
  {
   "what": "**Real-world facts** (out of 4 choices; guessing = 25%)",
   "dir": "up",
   "cells": [
    {
     "text": "35.0%",
     "best": false
    },
    {
     "text": "35.0%",
     "best": false
    },
    {
     "text": "35.0%",
     "best": false
    },
    {
     "text": "35.0%",
     "best": false
    },
    {
     "text": "40.2%",
     "best": true
    },
    {
     "text": "35.9%",
     "best": false
    },
    {
     "text": "35.9%",
     "best": false
    },
    {
     "text": "38.5%",
     "best": false
    },
    {
     "text": "35.0%",
     "best": false
    },
    {
     "text": "34.2%",
     "best": false
    },
    {
     "text": "35.0%",
     "best": false
    },
    {
     "text": "35.0%",
     "best": false
    },
    {
     "text": "35.0%",
     "best": false
    },
    {
     "text": "34.2%",
     "best": false
    },
    {
     "text": "35.9%",
     "best": false
    },
    {
     "text": "37.6%",
     "best": false
    },
    {
     "text": "33.3%",
     "best": false
    },
    {
     "text": "39.3%",
     "best": false
    }
   ]
  },
  {
   "what": "**Loss per letter** on held-out ordinary text",
   "dir": "down",
   "cells": [
    {
     "text": "0.7244",
     "best": false
    },
    {
     "text": "0.7246",
     "best": false
    },
    {
     "text": "0.7026",
     "best": true
    },
    {
     "text": "0.7232",
     "best": false
    },
    {
     "text": "0.7218",
     "best": false
    },
    {
     "text": "0.7235",
     "best": false
    },
    {
     "text": "0.7226",
     "best": false
    },
    {
     "text": "0.7260",
     "best": false
    },
    {
     "text": "0.7276",
     "best": false
    },
    {
     "text": "0.7184",
     "best": false
    },
    {
     "text": "0.7174",
     "best": false
    },
    {
     "text": "0.7144",
     "best": false
    },
    {
     "text": "0.7183",
     "best": false
    },
    {
     "text": "0.7168",
     "best": false
    },
    {
     "text": "0.7171",
     "best": false
    },
    {
     "text": "0.7152",
     "best": false
    },
    {
     "text": "0.7136",
     "best": false
    },
    {
     "text": "0.7161",
     "best": false
    }
   ]
  }
 ],
 "note": "– = can't be measured: too few right answers to count from (fewer than 30).",
 "progress": [
  {
   "run": "t50_pico50_text2qa_s1",
   "name": "Pico (Gen 1), seed 1 (new text)",
   "status": "scored",
   "start": "13:02:19",
   "done": "13:58:53"
  },
  {
   "run": "t50_sink_engram_once_text2qa_s1",
   "name": "256 + sink + Engram once 6.9%, rate 0.055 (workflow chosen), seed 1 (new text)",
   "status": "scored",
   "start": "13:58:54",
   "done": "14:39:34"
  },
  {
   "run": "t50_sink512_engram_share118_lr10_text2qa_s1",
   "name": "512 + sink + Engram every loop 11.8%, rate 0.11 (current champion), seed 1 (new text)",
   "status": "scored",
   "start": "14:39:35",
   "done": "15:23:03"
  },
  {
   "run": "t50_sink512_engram_share98_loopmatched_text2qa_s1",
   "name": "512 + sink + Engram 9.8%, loop-matched (should have worked), seed 1 (new text)",
   "status": "scored",
   "start": "15:36:17",
   "done": "16:19:06"
  },
  {
   "run": "t50_pico50_text2qa_s2",
   "name": "Pico (Gen 1), seed 2 (new text)",
   "status": "waiting",
   "start": null,
   "done": null
  },
  {
   "run": "t50_sink_engram_once_text2qa_s2",
   "name": "256 + sink + Engram once 6.9%, rate 0.055 (workflow chosen), seed 2 (new text)",
   "status": "waiting",
   "start": null,
   "done": null
  },
  {
   "run": "t50_sink512_engram_share118_lr10_text2qa_s2",
   "name": "512 + sink + Engram every loop 11.8%, rate 0.11 (current champion), seed 2 (new text)",
   "status": "waiting",
   "start": null,
   "done": null
  },
  {
   "run": "t50_sink512_engram_share98_loopmatched_text2qa_s2",
   "name": "512 + sink + Engram 9.8%, loop-matched (should have worked), seed 2 (new text)",
   "status": "waiting",
   "start": null,
   "done": null
  }
 ]
};
