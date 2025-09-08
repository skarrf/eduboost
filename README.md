# Dataset Processing Steps (Assignment)

## Step 1: Count Number of Data Rows (excluding header)

```
awk -F',' 'NR > 1' dataset.csv | wc -l
```

**Output:**
```
5000
```

## Step 2: Count Number of Columns from Header

```
head -1 dataset.csv | awk -F',' '{print NF}'
```

**Output:**
```
23
```

## Step 3: Cut First 7 Columns and Save to New File

```
cut -d',' -f8-23 dataset.csv > dataset2.csv
```


Remarks: This cuts first 6 columns

Note: might also cut "Grade" (now $9) and "Internet_Access_at_Home" (now $12) column

## Step 4: Inspect Categorical Columns

### Grade Column (now $9)
```
awk -F, 'NR > 1 {print $9}' dataset2.csv | sort | uniq -c
```
**Output:**
```
 997 A
1014 B
 975 C
1011 D
1003 F
```

### Extracurricular Activities (now $11)
```
awk -F, 'NR > 1 {print $11}' dataset2.csv | sort | uniq -c
```
**Output:**
```
2488 No
2512 Yes
```

### Internet Access at Home (now $12)
```
awk -F, 'NR > 1 {print $12}' dataset2.csv | sort | uniq -c
```
**Output:**
```
2480 No
2520 Yes
```

### Parent Education Level (now $13)
```
tail -n +2 dataset2.csv | awk -F, '{print $13}' | sort | uniq -c
```
**Output:**
```
1020 Bachelor's
 943 High School
1000 Master's
1025 None
1012 PhD
```

### Family Income Level (now $14)
```
tail -n +2 dataset2.csv | awk -F, '{print $14}' | sort | uniq -c
```
**Output:**
```
1639 High
1687 Low
1674 Medium
```

## Step 5: Check for Duplicates and Missing Values (Memorize for Presentation)

### Total Line Count
```
wc -l dataset2.csv
```

### Unique Line Count
```
sort dataset2.csv | uniq | wc -l
```

### Remove Duplicates
```
sort dataset2.csv | uniq > no_dupes.csv
```

**Output:**
```
Returns both 5001 so there are no duplicates.
```

### Check for Empty Fields (`,,`)
```
grep ',,' dataset2.csv | wc -l
```
**Output:**
```
Returns 0
```

### Remove Rows with Missing Values
```
grep -vE ',,' dataset2.csv > clean.csv
```

**Output:**
```
returns: 0 so no need for the 2nd cmd step, -vE finds NOT expression ',,'
```

## Step 6: Convert Text to Numbers

### 1. Grade (Column 9)
```
awk -F',' -v OFS=',' '{if ($9 == "A") $9 = 4; else if ($9 == "B") $9 = 3; else if ($9 == "C") $9 = 2; else if ($9 == "D") $9 = 1; else if ($9 == "F") $9 = 0; print}' dataset2.csv > dataset3.csv
```

```
awk -F',' -v OFS=',' '
{
    if ($9 == "A")        $9 = 4;
    else if ($9 == "B")   $9 = 3;
    else if ($9 == "C")   $9 = 2;
    else if ($9 == "D")   $9 = 1;
    else if ($9 == "F")   $9 = 0;
    print
}' dataset2.csv > dataset3.csv

```
**Output:**
```
Conversion:

A → 4

B → 3

C → 2

D → 1

F → 0
```

### 2. Extracurricular (Column 11)
```
awk -F',' -v OFS=',' '{if ($11 == "No") $11 = 0; else if ($11 == "Yes") $11 = 1; print}' dataset3.csv > dataset4.csv
```
```aiignore
awk -F',' -v OFS=',' '
{
    if ($11 == "No")      $11 = 0;
    else if ($11 == "Yes") $11 = 1;
    print
}' dataset3.csv > dataset4.csv

```
**Output:**
```
Conversion:

Yes → 1

No → 0
```

### 3. Internet Access (Column 12)
```
awk -F',' -v OFS=',' '{if ($12 == "No") $12 = 0; else if ($12 == "Yes") $12 = 1; print}' dataset4.csv > dataset5.csv
```
```
awk -F',' -v OFS=',' '
{
    if ($12 == "No")      $12 = 0;
    else if ($12 == "Yes") $12 = 1;
    print
}' dataset4.csv > dataset5.csv

```
**Output:**
```
Yes → 1

No → 0
```

### 4. Parent Education Level (Column 13)
```
awk -F',' -v OFS=',' "{if (\$13 == \"PhD\") \$13 = 4; else if (\$13 == \"Master's\") \$13 = 3; else if (\$13 == \"Bachelor's\") \$13 = 2; else if (\$13 == \"High School\") \$13 = 1; else if (\$13 == \"None\") \$13 = 0; print}" dataset5.csv > dataset6.csv
```
```
awk -F',' -v OFS=',' '
{
if ($13 == "PhD")         $13 = 4;
else if ($13 == "Master'\''s")   $13 = 3;
else if ($13 == "Bachelor'\''s") $13 = 2;
else if ($13 == "High School")  $13 = 1;
else if ($13 == "None")         $13 = 0;
print
}' dataset5.csv > dataset6.csv
```
**Output:**
```
Conversion:

PhD → 4

Master's → 3

Bachelor's → 2

High School → 1

None → 0
```

### 5. Family Income Level (Column 14)
```
awk -F',' -v OFS=',' '{if ($14 == "Low") $14 = 0; else if ($14 == "Medium") $14 = 1; else if ($14 == "High") $14 = 2; print}' dataset6.csv > clean.csv
```
```aiignore
awk -F',' -v OFS=',' '
{
    if ($14 == "Low")     $14 = 0;
    else if ($14 == "Medium") $14 = 1;
    else if ($14 == "High")   $14 = 2;
    print
}' dataset6.csv > clean.csv

```
**Output:**
```
Conversion:

Low → 0

Medium → 1

High → 2
```

_Final file: clean.csv is ready for training or modeling._

# Normalizing data
```
awk -F',' '
{
    for (i = 1; i <= NF; i++) {
        min[i] = (NR == 1 || $i < min[i]) ? $i : min[i];
        max[i] = (NR == 1 || $i > max[i]) ? $i : max[i];
        data[NR, i] = $i;
    }
    row_count = NR;
}
END {
    for (r = 1; r <= row_count; r++) {
        for (c = 1; c <= NF; c++) {
            val = data[r, c];
            min_val = min[c];
            max_val = max[c];
            norm = (max_val == min_val) ? 0 : (val - min_val) / (max_val - min_val);
            printf "%.17f%s", norm, (c < NF ? "," : "\n");
        }
    }
}
' data.csv > normalized_data.csv
```