# SPDX-License-Identifier: MIT OR Apache-2.0
# Fails unless executables A and B print the same non-empty gradient digest.
foreach(x A B)
  execute_process(COMMAND ${${x}} --digest OUTPUT_VARIABLE out_${x} RESULT_VARIABLE rc_${x} OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT rc_${x} EQUAL 0 OR out_${x} STREQUAL "")
    message(FATAL_ERROR "${${x}} --digest failed")
  endif()
endforeach()
message(STATUS "${out_A}")
if(NOT out_A STREQUAL out_B)
  message(FATAL_ERROR "digests differ: ${out_A} / ${out_B}")
endif()
