# Export verification

Original local v0.14 release: 135 manifest entries and ZIP CRC verified against the original SHA-256. Original test report recorded 255/255 passed in 13.047 seconds; this historical result includes the optional vendor and is not a source-only test result.

New source-only test run: 256 discovered/executed-or-skipped, 253 passed, 3 skipped, 0 failures/errors, 13.976 seconds. The three skipped checks require the deliberately excluded MailGuard source: actual MIME worker, disguised attachment, magic-byte detection. A new test confirms missing vendor returns `incomplete` with no verdict. All other inherited tests ran. CPU thread environment set to 2; fixture tests do not establish real-model or Windows acceptance. No live Gmail access, raw corpus acquisition or full v0.14 training performed.
