function test_neuroscanio()
% test_neuroscanio() - Headless MATLAB smoke and regression check for neuroscanio.

set(0, 'DefaultFigureVisible', 'off');
this_dir = fileparts(mfilename('fullpath'));
repo_root = fileparts(this_dir);

cnt_file = fullfile(repo_root, 'data', 'test.cnt');
assert(isfile(cnt_file), 'Missing test recording: %s', cnt_file);

cnt = loadcnt(cnt_file);
assert(isequal(size(cnt.data), [34, 270800]), 'Unexpected CNT data dimensions.');
assert(cnt.header.rate == 500, 'Unexpected CNT sampling rate.');
assert(cnt.ldnsamples == 270800, 'Unexpected CNT sample count.');

[EEG_cnt, com_cnt] = pop_loadcnt(cnt_file);
EEG_cnt = eeg_checkset(EEG_cnt);
assert(EEG_cnt.nbchan == 34 && EEG_cnt.pnts == 270800 && EEG_cnt.srate == 500);
assert(numel(EEG_cnt.event) == 320, 'Expected 320 non-keystroke events in data/test.cnt.');
assert(~isempty(strfind(com_cnt, 'pop_loadcnt')), 'Expected pop_loadcnt history command.');

EEG_keys = pop_loadcnt(cnt_file, 'keystroke', 'on');
assert(numel(EEG_keys.event) == 359, 'Expected 359 total events with keystrokes.');
assert(any(strcmp({EEG_keys.event.type}, 'keypad2')), 'Expected keypad2 event.');

EEG_crop = pop_loadcnt(cnt_file, 'sample1', 500, 'ldnsamples', 1000);
assert(EEG_crop.pnts == 1000, 'Expected 1000 cropped samples.');
assert(isequal(EEG_crop.data, EEG_cnt.data(:, 501:1500)), 'Cropped CNT samples mismatch.');

tmp_eeg = [tempname '.eeg'];
cleanup_tmp = onCleanup(@() delete_if_exists(tmp_eeg));
write_fixture_eeg(tmp_eeg);

[sig, accept, types, rt, resp, chan_names, pnts, sweeps, srate, xmin, xmax] = loadeeg(tmp_eeg);
assert(isequal(size(sig), [2, 102]), 'Unexpected loadeeg signal size.');
assert(isequal(accept, [1, 0]) && isequal(types, [11, 12]) && isequal(resp, [21, 22]));
assert(all(abs(rt - [0.125, 0.25]) < 1e-6));
assert(strcmp(deblank(char(chan_names(1, :))), 'Fz'));
assert(strcmp(deblank(char(chan_names(2, :))), 'Cz'));
assert(pnts == 51 && sweeps == 2 && srate == 100);
assert(abs(xmin - (-0.125)) < 1e-6 && abs(xmax - 0.375) < 1e-6);

[tmp_dir, tmp_name, tmp_ext] = fileparts(tmp_eeg);
[EEG_ep, com_ep] = pop_loadeeg([tmp_name tmp_ext], [tmp_dir filesep]);
EEG_ep = eeg_checkset(EEG_ep);
assert(isequal(size(EEG_ep.data), [2, 51, 2]), 'Unexpected pop_loadeeg data size.');
assert(numel(EEG_ep.event) == 4, 'Expected 2 TLE and 2 RT events.');
assert(~isempty(strfind(com_ep, 'pop_loadeeg')), 'Expected pop_loadeeg history command.');

check_roundtrip(cnt_file, 'int32');
testcases = getenv('EEGLAB_TESTCASES');
if isempty(testcases)
  fprintf('SKIPPED external CNT round trips and odd block size (EEGLAB_TESTCASES unset).\n');
else
  folder = fullfile(testcases, 'unittesting_binary', 'testfiles', 'neuroscan');
  check_roundtrip(fullfile(folder, 'TEST32BIT_WITHEVENT.CNT'), 'int32');
  blocked = fullfile(folder, 'TEST.CNT');
  check_roundtrip(blocked, 'int16');
  check_roundtrip(blocked, 'int16', 5);
end

fprintf('test_neuroscanio: PASSED\n');
end

function check_roundtrip(cnt_file, fmt, block_size)
assert(isfile(cnt_file), 'Missing test recording: %s', cnt_file);
opts = {'dataformat', fmt, 'precision', 'single'};
original = loadcnt(cnt_file, opts{:});
if nargin == 3
  original.header.channeloffset = block_size;
end
fprintf('CNT round trip: %s (%s, block size %g)\n', cnt_file, fmt, original.header.channeloffset);
tmp = [tempname '.cnt'];
cleanup_tmp = onCleanup(@() delete_if_exists(tmp));
writecnt(tmp, original, 'dataformat', fmt);
copy = loadcnt(tmp, opts{:});
assert(isequal(original.data, copy.data), 'CNT samples changed after writing %s.', cnt_file);
expected_header = original.header;
expected_header.numsamples = size(original.data, 2);
assert(isequaln(expected_header, copy.header), 'CNT header changed.');
assert(isequaln(original.electloc, copy.electloc), 'CNT electrodes changed.');
assert(isequaln(original.event, copy.event), 'CNT events changed.');
if nargin == 2  % Changing the block size deliberately changes the file layout.
  n = original.header.eventtablepos;
  expected = read_prefix(cnt_file, n);
  if original.header.numsamples ~= expected_header.numsamples
    % The four bytes at offset 864 hold the corrected little-endian count.
    expected(865:868) = mod(floor(expected_header.numsamples ./ 256.^(0:3)), 256);
  end
  assert(isequal(expected, read_prefix(tmp, n)), 'CNT bytes before event table changed.');
end

writecnt(tmp, copy, 'dataformat', fmt);
second = loadcnt(tmp, opts{:});
assert(isequal(original.data, second.data), 'CNT samples changed on second write.');

if nargin == 2
  % An inconsistent count can make automatic detection fall back to int16
  % after a 32-bit file has lost its optional trailing section.
  stale = copy;
  n = size(copy.data, 2);
  stale.header.numsamples = 2 * n + 1;
  full_lengths = {{}, {'ldnsamples', n}, {'lddur', n / copy.header.rate}, ...
                  {'ldnsamples', n, 'lddur', 0}};
  for k = 1:numel(full_lengths)
    length_opts = full_lengths{k};
    writecnt(tmp, stale, 'dataformat', fmt, length_opts{:});
    detected = loadcnt(tmp, 'precision', 'single');
    assert(detected.header.numsamples == n, 'Wrong sample count on automatic reload.');
    assert(strcmp(detected.dataformat, fmt), 'Wrong precision on automatic reload.');
    assert(isequal(detected.data, copy.data), 'Automatic reload changed CNT samples.');
    assert(isequaln(detected.event, copy.event), 'Automatic reload changed CNT events.');
  end

  % Whole microvolts should survive conversion to counts and back.
  microvolts = round(original.data);
  for precision = {'int16', 'int32'}
    original.data = cast(microvolts, precision{1});
    writecnt(tmp, original, 'dataformat', fmt);
    copy = loadcnt(tmp, opts{:});
    assert(isequal(round(copy.data), microvolts), 'CNT scaling changed %s input in %s.', precision{1}, cnt_file);
  end
end
end

function bytes = read_prefix(filename, n)
fid = fopen(filename, 'r');
assert(fid >= 0, 'Cannot open %s', filename);
cleanup_fid = onCleanup(@() fclose(fid));
bytes = fread(fid, n, '*uint8');
assert(numel(bytes) == n, 'Short read from %s', filename);
end

function delete_if_exists(p)
if isfile(p)
  delete(p);
end
end

function write_fixture_eeg(filepath)
fid = fopen(filepath, 'w', 'ieee-le');
assert(fid >= 0, 'Cannot create temporary .eeg file: %s', filepath);
cleanup_fid = onCleanup(@() fclose(fid));

header = zeros(1, 900, 'uint8');
header(1:8) = uint8('VERSION3');
header(363:364) = typecast(uint16(2), 'uint8');
header(369:370) = typecast(uint16(51), 'uint8');
header(371:372) = typecast(uint16(2), 'uint8');
header(377:378) = typecast(uint16(100), 'uint8');
header(506:509) = typecast(single(-0.125), 'uint8');
header(510:513) = typecast(single(0.375), 'uint8');
fwrite(fid, header, 'uint8');

labels = {'Fz', 'Cz'};
baselines = uint16([100, 200]);
sens = single([2.0, 4.0]);
calibs = single([1.0, 2.0]);
for ch = 1:2
  rec = zeros(1, 75, 'uint8');
  lbl = uint8(labels{ch});
  rec(1:numel(lbl)) = lbl;
  rec(48:49) = typecast(baselines(ch), 'uint8');
  rec(60:63) = typecast(sens(ch), 'uint8');
  rec(72:75) = typecast(calibs(ch), 'uint8');
  fwrite(fid, rec, 'uint8');
end

s1 = int16([100 + (1:51); 200 + 2 * (1:51)]);
s2 = int16([150 + (1:51); 250 + 2 * (1:51)]);
write_sweep(fid, uint8(1), uint16(11), single(0.125), uint16(21), s1);
write_sweep(fid, uint8(0), uint16(12), single(0.25), uint16(22), s2);
clear cleanup_fid;
end

function write_sweep(fid, accept, stype, rt, resp, samples)
fwrite(fid, accept, 'uint8');
fwrite(fid, stype, 'uint16');
fwrite(fid, uint16(1), 'uint16');
fwrite(fid, rt, 'single');
fwrite(fid, resp, 'uint16');
fwrite(fid, uint16(0), 'uint16');
fwrite(fid, samples(:), 'int16');
end
