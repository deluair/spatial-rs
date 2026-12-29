//! Zero-dependency CSV, spatial weights (GAL/GWT/COO), and deterministic JSON I/O utilities.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::error::{SpatialError, SpatialResult};
use crate::linalg::DenseMatrix;

/// In-memory tabular CSV representation parsed according to RFC 4180 rules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvTable {
    /// Column header names from the first record.
    pub headers: Vec<String>,
    /// Data rows; every row has length equal to `headers.len()`.
    pub rows: Vec<Vec<String>>,
}

impl CsvTable {
    /// Returns the number of data rows.
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.rows.len()
    }

    /// Returns the number of columns.
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.headers.len()
    }

    /// Looks up a column index by exact header name.
    #[must_use]
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h == name)
    }

    /// Extracts a string column by header name.
    pub fn extract_string_column(&self, name: &str) -> SpatialResult<Vec<String>> {
        let col = self
            .column_index(name)
            .ok_or_else(|| SpatialError::InvalidParameter {
                name: "column",
                detail: format!("column '{name}' not found in CSV headers"),
            })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for row in &self.rows {
            let val = row
                .get(col)
                .ok_or_else(|| SpatialError::DimensionMismatch {
                    expected: format!("at least {} columns", col + 1),
                    actual: format!("{} columns", row.len()),
                })?;
            out.push(val.clone());
        }
        Ok(out)
    }

    /// Extracts an integer `i64` column by header name.
    pub fn extract_i64_column(&self, name: &str) -> SpatialResult<Vec<i64>> {
        let col = self
            .column_index(name)
            .ok_or_else(|| SpatialError::InvalidParameter {
                name: "column",
                detail: format!("column '{name}' not found in CSV headers"),
            })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (r_idx, row) in self.rows.iter().enumerate() {
            let raw = row
                .get(col)
                .ok_or_else(|| SpatialError::ParseError {
                    line: r_idx + 2,
                    detail: format!("missing column index {col}"),
                })?
                .trim();
            let parsed = raw.parse::<i64>().map_err(|_| SpatialError::ParseError {
                line: r_idx + 2,
                detail: format!("invalid i64 value '{raw}' in column '{name}'"),
            })?;
            out.push(parsed);
        }
        Ok(out)
    }

    /// Extracts a numeric `f64` column by header name, verifying finiteness.
    pub fn extract_f64_column(&self, name: &str) -> SpatialResult<Vec<f64>> {
        let col = self
            .column_index(name)
            .ok_or_else(|| SpatialError::InvalidParameter {
                name: "column",
                detail: format!("column '{name}' not found in CSV headers"),
            })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (r_idx, row) in self.rows.iter().enumerate() {
            let raw = row
                .get(col)
                .ok_or_else(|| SpatialError::ParseError {
                    line: r_idx + 2,
                    detail: format!("missing column index {col}"),
                })?
                .trim();
            let parsed = raw.parse::<f64>().map_err(|_| SpatialError::ParseError {
                line: r_idx + 2,
                detail: format!("invalid f64 value '{raw}' in column '{name}'"),
            })?;
            if !parsed.is_finite() {
                return Err(SpatialError::NonFiniteInput {
                    context: "CsvTable::extract_f64_column",
                });
            }
            out.push(parsed);
        }
        Ok(out)
    }

    /// Extracts a dense design matrix from named columns, optionally prepending an intercept column of ones.
    pub fn extract_design_matrix(
        &self,
        col_names: &[&str],
        add_intercept: bool,
    ) -> SpatialResult<(DenseMatrix, Vec<String>)> {
        let nrows = self.rows.len();
        if nrows == 0 {
            return Err(SpatialError::InsufficientSampleSize {
                required: 1,
                actual: 0,
                context: "CsvTable::extract_design_matrix",
            });
        }
        let ncols = col_names.len() + usize::from(add_intercept);
        if ncols == 0 {
            return Err(SpatialError::InvalidParameter {
                name: "col_names",
                detail: "design matrix must have at least one column".to_string(),
            });
        }

        let mut extracted_cols = Vec::with_capacity(col_names.len());
        for &name in col_names {
            extracted_cols.push(self.extract_f64_column(name)?);
        }

        let mut names = Vec::with_capacity(ncols);
        if add_intercept {
            names.push("intercept".to_string());
        }
        for &name in col_names {
            names.push(name.to_string());
        }

        let mut data = Vec::with_capacity(nrows * ncols);
        for r in 0..nrows {
            if add_intercept {
                data.push(1.0);
            }
            for col in &extracted_cols {
                data.push(col[r]);
            }
        }
        let mat = DenseMatrix::from_vec(nrows, ncols, data)?;
        Ok((mat, names))
    }
}

/// Parses an RFC-4180 CSV string into a [`CsvTable`].
pub fn parse_csv_str(input: &str) -> SpatialResult<CsvTable> {
    let content = input.strip_prefix('\u{feff}').unwrap_or(input);
    let mut records: Vec<(usize, Vec<String>)> = Vec::new();
    let mut current_row: Vec<String> = Vec::new();
    let mut current_field = String::new();
    let mut in_quotes = false;
    let mut field_started_quoted = false;
    let mut at_field_start = true;
    let mut line_num = 1usize;
    let mut record_start_line = 1usize;

    let mut chars = content.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_quotes {
            match ch {
                '"' => {
                    if chars.peek() == Some(&'"') {
                        let _ = chars.next();
                        current_field.push('"');
                    } else {
                        in_quotes = false;
                    }
                }
                '\n' => {
                    line_num += 1;
                    current_field.push('\n');
                }
                '\r' => {
                    if chars.peek() == Some(&'\n') {
                        let _ = chars.next();
                    }
                    line_num += 1;
                    current_field.push('\n');
                }
                other => current_field.push(other),
            }
        } else {
            match ch {
                '"' if at_field_start => {
                    in_quotes = true;
                    field_started_quoted = true;
                    at_field_start = false;
                }
                ',' => {
                    current_row.push(std::mem::take(&mut current_field));
                    at_field_start = true;
                    field_started_quoted = false;
                }
                '\n' => {
                    current_row.push(std::mem::take(&mut current_field));
                    if !(current_row.len() == 1
                        && current_row[0].is_empty()
                        && !field_started_quoted)
                    {
                        records.push((record_start_line, std::mem::take(&mut current_row)));
                    } else {
                        current_row.clear();
                    }
                    line_num += 1;
                    record_start_line = line_num;
                    at_field_start = true;
                    field_started_quoted = false;
                }
                '\r' => {
                    if chars.peek() == Some(&'\n') {
                        let _ = chars.next();
                    }
                    current_row.push(std::mem::take(&mut current_field));
                    if !(current_row.len() == 1
                        && current_row[0].is_empty()
                        && !field_started_quoted)
                    {
                        records.push((record_start_line, std::mem::take(&mut current_row)));
                    } else {
                        current_row.clear();
                    }
                    line_num += 1;
                    record_start_line = line_num;
                    at_field_start = true;
                    field_started_quoted = false;
                }
                other => {
                    current_field.push(other);
                    at_field_start = false;
                }
            }
        }
    }

    if in_quotes {
        return Err(SpatialError::ParseError {
            line: record_start_line,
            detail: "unterminated quoted CSV field".to_string(),
        });
    }

    if !current_row.is_empty() || !current_field.is_empty() || field_started_quoted {
        current_row.push(current_field);
        records.push((record_start_line, current_row));
    }

    if records.is_empty() {
        return Err(SpatialError::ParseError {
            line: 1,
            detail: "CSV input is empty (missing header row)".to_string(),
        });
    }

    let mut iter = records.into_iter();
    let (_, headers) = iter.next().ok_or_else(|| SpatialError::ParseError {
        line: 1,
        detail: "CSV input is empty".to_string(),
    })?;
    let expected_cols = headers.len();
    let mut rows = Vec::new();
    for (rec_line, row) in iter {
        if row.len() != expected_cols {
            return Err(SpatialError::ParseError {
                line: rec_line,
                detail: format!(
                    "CSV column count mismatch: expected {expected_cols}, got {}",
                    row.len()
                ),
            });
        }
        rows.push(row);
    }

    Ok(CsvTable { headers, rows })
}

/// Streaming record-by-record RFC-4180 CSV reader over any `BufRead` source.
pub struct CsvStreamReader<R: BufRead> {
    reader: R,
    headers: Vec<String>,
    line_num: usize,
    buf: String,
    finished: bool,
}

impl CsvStreamReader<BufReader<File>> {
    /// Opens a streaming CSV reader directly from a filesystem path.
    pub fn from_path(path: &Path) -> SpatialResult<Self> {
        let file = File::open(path)?;
        CsvStreamReader::new(BufReader::new(file))
    }
}

impl<R: BufRead> CsvStreamReader<R> {
    /// Opens a streaming CSV reader and parses the initial header row.
    pub fn new(mut reader: R) -> SpatialResult<Self> {
        let mut buf = String::new();
        let mut line_num = 1usize;
        let mut finished = false;
        let Some((_start_line, headers)) =
            read_next_csv_record(&mut reader, &mut buf, &mut line_num, &mut finished)?
        else {
            return Err(SpatialError::ParseError {
                line: 1,
                detail: "CSV input is empty (missing header row)".to_string(),
            });
        };
        Ok(Self {
            reader,
            headers,
            line_num,
            buf,
            finished,
        })
    }

    /// Returns the parsed CSV column headers.
    #[must_use]
    pub fn headers(&self) -> &[String] {
        &self.headers
    }

    /// Reads and validates the next CSV data record, or returns `Ok(None)` at EOF.
    pub fn next_record(&mut self) -> SpatialResult<Option<Vec<String>>> {
        if self.finished {
            return Ok(None);
        }
        let Some((rec_line, fields)) = read_next_csv_record(
            &mut self.reader,
            &mut self.buf,
            &mut self.line_num,
            &mut self.finished,
        )?
        else {
            return Ok(None);
        };
        if fields.len() != self.headers.len() {
            return Err(SpatialError::ParseError {
                line: rec_line,
                detail: format!(
                    "CSV column count mismatch: expected {}, got {}",
                    self.headers.len(),
                    fields.len()
                ),
            });
        }
        Ok(Some(fields))
    }
}

impl<R: BufRead> Iterator for CsvStreamReader<R> {
    type Item = SpatialResult<Vec<String>>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.next_record() {
            Ok(Some(row)) => Some(Ok(row)),
            Ok(None) => None,
            Err(e) => {
                self.finished = true;
                Some(Err(e))
            }
        }
    }
}

fn read_next_csv_record<R: BufRead>(
    reader: &mut R,
    line_buf: &mut String,
    line_num: &mut usize,
    finished: &mut bool,
) -> SpatialResult<Option<(usize, Vec<String>)>> {
    loop {
        line_buf.clear();
        let n_bytes = reader.read_line(line_buf)?;
        if n_bytes == 0 {
            *finished = true;
            return Ok(None);
        }
        let record_start_line = *line_num;
        let first_slice = if record_start_line == 1 {
            line_buf
                .strip_prefix('\u{feff}')
                .unwrap_or(line_buf.as_str())
        } else {
            line_buf.as_str()
        };

        let mut row: Vec<String> = Vec::new();
        let mut field = String::new();
        let mut in_quotes = false;
        let mut field_started_quoted = false;
        let mut at_field_start = true;
        let mut chunk = first_slice.to_string();

        loop {
            let mut chars = chunk.chars().peekable();
            let mut record_done = false;
            while let Some(ch) = chars.next() {
                if in_quotes {
                    match ch {
                        '"' => {
                            if chars.peek() == Some(&'"') {
                                let _ = chars.next();
                                field.push('"');
                            } else {
                                in_quotes = false;
                            }
                        }
                        '\n' => {
                            *line_num += 1;
                            field.push('\n');
                        }
                        '\r' => {
                            if chars.peek() == Some(&'\n') {
                                let _ = chars.next();
                            }
                            *line_num += 1;
                            field.push('\n');
                        }
                        other => field.push(other),
                    }
                } else {
                    match ch {
                        '"' if at_field_start => {
                            in_quotes = true;
                            field_started_quoted = true;
                            at_field_start = false;
                        }
                        ',' => {
                            row.push(std::mem::take(&mut field));
                            at_field_start = true;
                            field_started_quoted = false;
                        }
                        '\n' => {
                            *line_num += 1;
                            record_done = true;
                            break;
                        }
                        '\r' => {
                            if chars.peek() == Some(&'\n') {
                                let _ = chars.next();
                            }
                            *line_num += 1;
                            record_done = true;
                            break;
                        }
                        other => {
                            field.push(other);
                            at_field_start = false;
                        }
                    }
                }
            }

            if record_done {
                row.push(field);
                break;
            }
            if !in_quotes {
                // EOF without trailing newline.
                row.push(field);
                *finished = true;
                break;
            }
            // Quoted field spans across physical newline; stream next physical line.
            line_buf.clear();
            let more = reader.read_line(line_buf)?;
            if more == 0 {
                return Err(SpatialError::ParseError {
                    line: record_start_line,
                    detail: "unterminated quoted CSV field".to_string(),
                });
            }
            chunk.clear();
            chunk.push_str(line_buf);
        }

        if row.len() == 1 && row[0].is_empty() && !field_started_quoted {
            if *finished {
                return Ok(None);
            }
            continue;
        }
        return Ok(Some((record_start_line, row)));
    }
}

/// Reads an RFC-4180 CSV file from `path` via streaming buffered I/O.
pub fn read_csv(path: &Path) -> SpatialResult<CsvTable> {
    let mut stream = CsvStreamReader::from_path(path)?;
    let headers = stream.headers().to_vec();
    let mut rows = Vec::new();
    while let Some(row) = stream.next_record()? {
        rows.push(row);
    }
    Ok(CsvTable { headers, rows })
}

fn write_csv_field<W: Write>(writer: &mut W, field: &str) -> SpatialResult<()> {
    let needs_quotes = field
        .bytes()
        .any(|b| b == b',' || b == b'"' || b == b'\n' || b == b'\r');
    if needs_quotes {
        writer.write_all(b"\"")?;
        for ch in field.chars() {
            if ch == '"' {
                writer.write_all(b"\"\"")?;
            } else {
                let mut enc = [0u8; 4];
                writer.write_all(ch.encode_utf8(&mut enc).as_bytes())?;
            }
        }
        writer.write_all(b"\"")?;
    } else {
        writer.write_all(field.as_bytes())?;
    }
    Ok(())
}

/// Writes `table` to an RFC-4180 CSV file at `path`.
pub fn write_csv(path: &Path, table: &CsvTable) -> SpatialResult<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    for (idx, h) in table.headers.iter().enumerate() {
        if idx > 0 {
            writer.write_all(b",")?;
        }
        write_csv_field(&mut writer, h)?;
    }
    writer.write_all(b"\n")?;
    for row in &table.rows {
        if row.len() != table.headers.len() {
            return Err(SpatialError::DimensionMismatch {
                expected: format!("{} columns", table.headers.len()),
                actual: format!("{} columns", row.len()),
            });
        }
        for (idx, cell) in row.iter().enumerate() {
            if idx > 0 {
                writer.write_all(b",")?;
            }
            write_csv_field(&mut writer, cell)?;
        }
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    Ok(())
}

/// Coordinate-list (COO) directed weighted edge `(row, col, weight)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CooEdge {
    /// Zero-based row (origin) unit index.
    pub row: usize,
    /// Zero-based column (neighbor) unit index.
    pub col: usize,
    /// Edge weight.
    pub weight: f64,
}

/// Reads a sparse spatial weights edge list from a 3-column CSV (`row,col,weight`).
pub fn read_coo_csv(path: &Path) -> SpatialResult<(usize, Vec<CooEdge>)> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut edges = Vec::new();
    let mut max_idx: Option<usize> = None;

    for (idx, line_res) in reader.lines().enumerate() {
        let line_no = idx + 1;
        let line = line_res?;
        let trimmed = line.trim().trim_start_matches('\u{feff}');
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if parts.len() != 3 {
            return Err(SpatialError::ParseError {
                line: line_no,
                detail: format!(
                    "expected 3 comma-separated fields (row,col,weight), got {}",
                    parts.len()
                ),
            });
        }
        let row = match parts[0].parse::<usize>() {
            Ok(v) => v,
            Err(_) if line_no == 1 => continue, // Skip header line
            Err(_) => {
                return Err(SpatialError::ParseError {
                    line: line_no,
                    detail: format!("invalid row index '{}'", parts[0]),
                });
            }
        };
        let col = parts[1]
            .parse::<usize>()
            .map_err(|_| SpatialError::ParseError {
                line: line_no,
                detail: format!("invalid col index '{}'", parts[1]),
            })?;
        let weight = parts[2]
            .parse::<f64>()
            .map_err(|_| SpatialError::ParseError {
                line: line_no,
                detail: format!("invalid weight '{}'", parts[2]),
            })?;
        if !weight.is_finite() {
            return Err(SpatialError::NonFiniteInput {
                context: "io::read_coo_csv",
            });
        }
        let hi = row.max(col);
        max_idx = Some(match max_idx {
            Some(prev) => prev.max(hi),
            None => hi,
        });
        edges.push(CooEdge { row, col, weight });
    }

    let n = max_idx.map_or(0, |m| m + 1);
    Ok((n, edges))
}

/// Writes sparse COO directed weighted edges (`row,col,weight`) to a 3-column CSV file.
pub fn write_coo_csv(path: &Path, edges: &[CooEdge]) -> SpatialResult<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    writer.write_all(b"row,col,weight\n")?;
    for e in edges {
        if !e.weight.is_finite() {
            return Err(SpatialError::NonFiniteInput {
                context: "io::write_coo_csv",
            });
        }
        writeln!(writer, "{},{},{:.16e}", e.row, e.col, e.weight)?;
    }
    writer.flush()?;
    Ok(())
}

/// Reads a GeoDa `.gal` contiguity file and returns `(n, edges)`.
pub fn read_gal(path: &Path) -> SpatialResult<(usize, Vec<CooEdge>)> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut lines: Vec<(usize, String)> = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        lines.push((idx + 1, line_res?));
    }
    if lines.is_empty() {
        return Err(SpatialError::ParseError {
            line: 1,
            detail: "empty GAL file".to_string(),
        });
    }

    let header_tokens: Vec<&str> = lines[0].1.split_whitespace().collect();
    let n: usize = match header_tokens.len() {
        1 => header_tokens[0]
            .parse::<usize>()
            .map_err(|_| SpatialError::ParseError {
                line: 1,
                detail: format!(
                    "invalid observation count '{}' in GAL header",
                    header_tokens[0]
                ),
            })?,
        len if len >= 2 => {
            header_tokens[1]
                .parse::<usize>()
                .map_err(|_| SpatialError::ParseError {
                    line: 1,
                    detail: format!(
                        "invalid observation count '{}' in GAL header",
                        header_tokens[1]
                    ),
                })?
        }
        _ => {
            return Err(SpatialError::ParseError {
                line: 1,
                detail: "blank GAL header line".to_string(),
            });
        }
    };

    let mut id_to_idx: HashMap<String, usize> = HashMap::with_capacity(n);
    let mut raw_adj: Vec<(usize, Vec<String>, usize)> = Vec::with_capacity(n);
    let mut cursor = 1usize;

    for unit_idx in 0..n {
        if cursor >= lines.len() {
            return Err(SpatialError::ParseError {
                line: lines.last().map_or(1, |x| x.0),
                detail: format!("unexpected EOF in GAL file while reading unit {unit_idx} of {n}"),
            });
        }
        let (hdr_line_no, ref hdr_line) = lines[cursor];
        cursor += 1;
        let parts: Vec<&str> = hdr_line.split_whitespace().collect();
        if parts.len() < 2 {
            return Err(SpatialError::ParseError {
                line: hdr_line_no,
                detail: "expected '<id> <neighbor_count>' line in GAL file".to_string(),
            });
        }
        let unit_id = parts[0].to_string();
        let k: usize = parts[1]
            .parse::<usize>()
            .map_err(|_| SpatialError::ParseError {
                line: hdr_line_no,
                detail: format!("invalid neighbor count '{}'", parts[1]),
            })?;
        id_to_idx.insert(unit_id, unit_idx);

        let mut nbr_ids = Vec::with_capacity(k);
        let nbr_line_no = if cursor < lines.len() {
            lines[cursor].0
        } else {
            hdr_line_no
        };
        if k > 0 {
            if cursor >= lines.len() {
                return Err(SpatialError::ParseError {
                    line: hdr_line_no,
                    detail: format!("missing neighbor line for unit {unit_idx}"),
                });
            }
            for tok in lines[cursor].1.split_whitespace() {
                nbr_ids.push(tok.to_string());
            }
            cursor += 1;
            if nbr_ids.len() != k {
                return Err(SpatialError::ParseError {
                    line: nbr_line_no,
                    detail: format!("expected {k} neighbors, found {}", nbr_ids.len()),
                });
            }
        } else if cursor < lines.len() && lines[cursor].1.trim().is_empty() {
            cursor += 1;
        }
        raw_adj.push((unit_idx, nbr_ids, nbr_line_no));
    }

    let mut edges = Vec::new();
    for (row, nbr_ids, line_no) in raw_adj {
        for nbr in nbr_ids {
            let &col = id_to_idx
                .get(&nbr)
                .ok_or_else(|| SpatialError::ParseError {
                    line: line_no,
                    detail: format!("unknown neighbor id '{nbr}' in GAL file"),
                })?;
            edges.push(CooEdge {
                row,
                col,
                weight: 1.0,
            });
        }
    }

    Ok((n, edges))
}

/// Reads a GeoDa `.gwt` distance/general weights file and returns `(n, edges)`.
pub fn read_gwt(path: &Path) -> SpatialResult<(usize, Vec<CooEdge>)> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut lines_iter = reader.lines().enumerate();

    let Some((_, first_res)) = lines_iter.next() else {
        return Err(SpatialError::ParseError {
            line: 1,
            detail: "empty GWT file".to_string(),
        });
    };
    let first_line = first_res?;
    let header_tokens: Vec<&str> = first_line.split_whitespace().collect();
    let n: usize = match header_tokens.len() {
        1 => header_tokens[0]
            .parse::<usize>()
            .map_err(|_| SpatialError::ParseError {
                line: 1,
                detail: format!(
                    "invalid observation count '{}' in GWT header",
                    header_tokens[0]
                ),
            })?,
        len if len >= 2 => {
            header_tokens[1]
                .parse::<usize>()
                .map_err(|_| SpatialError::ParseError {
                    line: 1,
                    detail: format!(
                        "invalid observation count '{}' in GWT header",
                        header_tokens[1]
                    ),
                })?
        }
        _ => {
            return Err(SpatialError::ParseError {
                line: 1,
                detail: "blank GWT header line".to_string(),
            });
        }
    };

    let mut raw_records: Vec<(usize, String, String, f64)> = Vec::new();
    let mut all_usize = true;
    let mut min_usize = usize::MAX;
    let mut max_usize = 0usize;

    for (idx, line_res) in lines_iter {
        let line_no = idx + 1;
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() < 3 {
            return Err(SpatialError::ParseError {
                line: line_no,
                detail: format!("expected 3 fields in GWT edge line, got {}", parts.len()),
            });
        }
        let weight = parts[2]
            .parse::<f64>()
            .map_err(|_| SpatialError::ParseError {
                line: line_no,
                detail: format!("invalid weight '{}' in GWT file", parts[2]),
            })?;
        if !weight.is_finite() {
            return Err(SpatialError::NonFiniteInput {
                context: "io::read_gwt",
            });
        }
        if all_usize {
            if let (Ok(a), Ok(b)) = (parts[0].parse::<usize>(), parts[1].parse::<usize>()) {
                min_usize = min_usize.min(a).min(b);
                max_usize = max_usize.max(a).max(b);
            } else {
                all_usize = false;
            }
        }
        raw_records.push((line_no, parts[0].to_string(), parts[1].to_string(), weight));
    }

    let mut edges = Vec::with_capacity(raw_records.len());
    if all_usize && !raw_records.is_empty() && min_usize >= 1 && max_usize <= n {
        for (_, o, d, weight) in raw_records {
            let row = o.parse::<usize>().map_err(|_| SpatialError::ParseError {
                line: 1,
                detail: format!("invalid integer id '{o}'"),
            })? - 1;
            let col = d.parse::<usize>().map_err(|_| SpatialError::ParseError {
                line: 1,
                detail: format!("invalid integer id '{d}'"),
            })? - 1;
            edges.push(CooEdge { row, col, weight });
        }
    } else if all_usize && !raw_records.is_empty() && max_usize < n {
        for (_, o, d, weight) in raw_records {
            let row = o.parse::<usize>().map_err(|_| SpatialError::ParseError {
                line: 1,
                detail: format!("invalid integer id '{o}'"),
            })?;
            let col = d.parse::<usize>().map_err(|_| SpatialError::ParseError {
                line: 1,
                detail: format!("invalid integer id '{d}'"),
            })?;
            edges.push(CooEdge { row, col, weight });
        }
    } else {
        let mut id_map: HashMap<String, usize> = HashMap::with_capacity(n);
        for (line_no, o, d, weight) in raw_records {
            let next_id = id_map.len();
            let row = *id_map.entry(o).or_insert(next_id);
            let next_id = id_map.len();
            let col = *id_map.entry(d).or_insert(next_id);
            if row >= n || col >= n {
                return Err(SpatialError::ParseError {
                    line: line_no,
                    detail: format!("GWT contains more unique IDs than declared n = {n}"),
                });
            }
            edges.push(CooEdge { row, col, weight });
        }
    }

    Ok((n, edges))
}

/// Minimal zero-dependency JSON value tree for deterministic CLI and benchmark serialization.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// Finite JSON IEEE-754 number (`NaN`/`inf` serialize as `null`).
    Number(f64),
    /// UTF-8 JSON string.
    String(String),
    /// Ordered JSON array.
    Array(Vec<JsonValue>),
    /// Insertion-ordered JSON object key-value pairs.
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Serializes this value into compact RFC-8259 JSON.
    #[must_use]
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_compact(&mut out);
        out
    }

    /// Serializes this value into human-readable indented JSON (2-space indent).
    #[must_use]
    pub fn to_json_pretty(&self) -> String {
        let mut out = String::new();
        self.write_pretty(&mut out, 0);
        out
    }

    fn write_compact(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Number(x) => {
                if !x.is_finite() {
                    out.push_str("null");
                } else if *x == 0.0 {
                    out.push('0');
                } else {
                    let ax = x.abs();
                    if !(1e-4..1e16).contains(&ax) {
                        out.push_str(&format!("{x:e}"));
                    } else {
                        out.push_str(&format!("{x}"));
                    }
                }
            }
            Self::String(s) => write_escaped_json_string(s, out),
            Self::Array(items) => {
                out.push('[');
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    item.write_compact(out);
                }
                out.push(']');
            }
            Self::Object(entries) => {
                out.push('{');
                for (idx, (k, v)) in entries.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    write_escaped_json_string(k, out);
                    out.push(':');
                    v.write_compact(out);
                }
                out.push('}');
            }
        }
    }

    fn write_pretty(&self, out: &mut String, indent: usize) {
        match self {
            Self::Array(items) if !items.is_empty() => {
                out.push_str("[\n");
                let child_indent = indent + 2;
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(",\n");
                    }
                    for _ in 0..child_indent {
                        out.push(' ');
                    }
                    item.write_pretty(out, child_indent);
                }
                out.push('\n');
                for _ in 0..indent {
                    out.push(' ');
                }
                out.push(']');
            }
            Self::Object(entries) if !entries.is_empty() => {
                out.push_str("{\n");
                let child_indent = indent + 2;
                for (idx, (k, v)) in entries.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(",\n");
                    }
                    for _ in 0..child_indent {
                        out.push(' ');
                    }
                    write_escaped_json_string(k, out);
                    out.push_str(": ");
                    v.write_pretty(out, child_indent);
                }
                out.push('\n');
                for _ in 0..indent {
                    out.push(' ');
                }
                out.push('}');
            }
            _ => self.write_compact(out),
        }
    }
}

fn write_escaped_json_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
