import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from mlxtend.frequent_patterns import apriori, association_rules

# =========================================================
# GLOBAL STYLE
# =========================================================

plt.style.use('ggplot')

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = [
    'DejaVu Sans',
    'Liberation Sans',
    'Arial',
    'Helvetica',
    'sans-serif'
]
plt.rcParams['axes.titleweight'] = 'bold'

# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_excel('data_penjualan.xlsx')

# =========================================================
# PREPARATION
# =========================================================

df['tgl_transaksi'] = pd.to_datetime(df['tgl_transaksi'])

df['jumlah_terjual'] = pd.to_numeric(
    df['jumlah_terjual'],
    errors='coerce'
)

df['harga'] = pd.to_numeric(
    df['harga'],
    errors='coerce'
)

df['total_nilai'] = pd.to_numeric(
    df['total_nilai'],
    errors='coerce'
)

# =========================================================
# DAILY SALES AGGREGATION
# =========================================================

daily_sales = (
    df.groupby(
        ['tgl_transaksi', 'kode_produk', 'nama_produk'],
        as_index=False
    )['total_nilai']
    .sum()
)

daily_sales = daily_sales.sort_values(
    by=['kode_produk', 'tgl_transaksi']
)

# =========================================================
# MOVING AVERAGE 3 HARI
# =========================================================

daily_sales['ma_3'] = (
    daily_sales.groupby('kode_produk')['total_nilai']
    .transform(
        lambda x: x.rolling(
            window=3,
            min_periods=3
        ).mean()
    )
)

daily_sales = daily_sales.dropna(
    subset=['ma_3']
)

# =========================================================
# DETECT RISING TREND
# =========================================================

daily_sales['prev_ma'] = (
    daily_sales.groupby('kode_produk')['ma_3']
    .shift(1)
)

daily_sales['is_rising'] = (
    daily_sales['ma_3']
    > daily_sales['prev_ma']
)

# =========================================================
# CALCULATE STREAK
# =========================================================

def calculate_streak(group):

    streak = []
    count = 0

    for val in group['is_rising']:

        if val:
            count += 1
        else:
            count = 0

        streak.append(count)

    group['consecutive_days'] = streak

    return group

daily_sales = (
    daily_sales.groupby(
        'kode_produk',
        group_keys=False
    )
    .apply(calculate_streak)
)

# =========================================================
# FILTER RISING STAR
# =========================================================

rising_star = daily_sales[
    daily_sales['consecutive_days'] >= 12
].copy()

# =========================================================
# HELPER FORMAT ANGKA TANPA TRAILING ZERO
# =========================================================

def fmt(x):
    val = round(x, 2)
    if val == int(val):
        return int(val)
    s = f'{val:.2f}'.rstrip('0')
    return s  # return string, bukan float

# =========================================================
# SUMMARY RISING STAR
# =========================================================

summary_list = []

for kode_produk in rising_star['kode_produk'].unique():

    # Ambil semua data produk ini dari daily_sales
    all_data = daily_sales[
        daily_sales['kode_produk'] == kode_produk
    ].sort_values('tgl_transaksi').reset_index(drop=True)

    nama_produk = all_data['nama_produk'].iloc[0]

    # Cari index pertama yang consecutive_days >= 12
    first_hit_idx = all_data[
        all_data['consecutive_days'] >= 12
    ].index[0]

    # Backtrack ke awal sesi tren naik (cari titik consecutive = 1)
    # dengan mundur selama is_rising = True
    start_idx = first_hit_idx
    while start_idx > 0 and all_data.loc[start_idx - 1, 'is_rising']:
        start_idx -= 1

    start_ma = all_data.loc[start_idx, 'ma_3']

    # Titik akhir = baris terakhir dari rising_star produk ini
    temp = rising_star[
        rising_star['kode_produk'] == kode_produk
    ].sort_values('tgl_transaksi')

    end_ma = temp['ma_3'].iloc[-1]

    growth_pct = round(
        ((end_ma / start_ma) - 1) * 100,
        2
    )

    total_penjualan = (
        df[
            df['kode_produk'] == kode_produk
        ]['total_nilai']
        .sum()
    )

    summary_list.append({
        'Kode Produk': kode_produk,
        'Nama Produk': nama_produk,
        'Growth %': fmt(growth_pct),
        'Total Penjualan': int(total_penjualan)
    })

# =========================================================
# SUMMARY DATAFRAME
# =========================================================

summary = pd.DataFrame(summary_list)

# kalau kosong biar ga error
if len(summary) == 0:

    summary = pd.DataFrame(columns=[
        'Kode Produk',
        'Nama Produk',
        'Growth %',
        'Total Penjualan'
    ])

else:

    summary = summary.sort_values(
        by='Growth %',
        ascending=False,
        key=lambda x: pd.to_numeric(x, errors='coerce')
    )

# =========================================================
# DATAFRAME UNTUK VISUAL
# =========================================================

final_report = summary.copy()

if len(final_report) > 0:

    final_report.columns = [
        'kode_produk',
        'nama_produk',
        'Growth_Pct',
        'total_penjualan'
    ]

daily_df = daily_sales.copy()

# =========================================================
# NORMALIZATION BASE 100
# =========================================================

daily_df['Normalized'] = (
    daily_df.groupby('kode_produk')['ma_3']
    .transform(
        lambda x: (
            x / x.iloc[0]
        ) * 100
    )
)

# =========================================================
# FILTER RISING STAR FOR PLOT
# =========================================================

if len(summary) > 0:

    rising_codes = (
        final_report['kode_produk']
        .tolist()
    )

    plot_df = daily_df[
        daily_df['kode_produk']
        .isin(rising_codes)
    ].copy()

else:

    plot_df = pd.DataFrame()

# =========================================================
# TOP 3 SALES
# =========================================================

top3_sales = (
    df.groupby(
        ['kode_produk', 'nama_produk']
    )['total_nilai']
    .sum()
    .reset_index()
    .sort_values(
        by='total_nilai',
        ascending=False
    )
    .head(3)
)

top3_codes = (
    top3_sales['kode_produk']
    .tolist()
)

top3_plot_df = daily_df[
    daily_df['kode_produk']
    .isin(top3_codes)
].copy()

# =========================================================
# CUSTOM COLOR & DEFAULT
# =========================================================

custom_palette = [
    '#FFD700',
    '#C0C0C0',
    '#CD7F32',
    '#2ecc71',
    '#3498db',
    '#9b59b6',
    '#e74c3c',
    '#34495e'
]

default_color = '#95a5a6'

grey_colors = [
    '#B0B0B0',
    '#909090',
    '#707070'
]

# =========================================================
# VISUALISASI INDEX BASE 100
# =========================================================

if len(plot_df) > 0:

    # =====================================================
    # FIGURE
    # =====================================================

    fig = plt.figure(
        figsize=(15, 8),
        dpi=100
    )

    ax = fig.add_subplot(111)

    # =====================================================
    # SORT REPORT BERDASARKAN GROWTH_PCT (SESUAI SNIPPET RESMI)
    # RANKING & WARNA BERLAKU UNTUK KEDUA CHART
    # =====================================================

    sorted_report = final_report.sort_values(
        by='Growth_Pct',
        ascending=False,
        key=lambda x: pd.to_numeric(x, errors='coerce')
    )

    color_mapping = {}
    rank_mapping = {}

    for i, row in enumerate(
        sorted_report.itertuples()
    ):

        kode_produk = row.kode_produk

        color_mapping[kode_produk] = (
            custom_palette[i]
            if i < len(custom_palette)
            else default_color
        )

        rank_mapping[kode_produk] = i + 1

    # =====================================================
    # TOP 3 SALES PLOT
    # =====================================================

    for idx, (
        kode_produk,
        group
    ) in enumerate(
        top3_plot_df.groupby(
            'kode_produk'
        )
    ):

        nama_produk = (
            group['nama_produk']
            .iloc[0]
        )

        grey_color = (
            grey_colors[idx]
            if idx < len(grey_colors)
            else '#808080'
        )

        ax.plot(
            group['tgl_transaksi'],
            group['Normalized'],
            linestyle='--',
            linewidth=2,
            marker='o',
            markersize=3,
            color=grey_color,
            alpha=0.7,
            label=f"Top Sales: {nama_produk}"
        )

    # =====================================================
    # RISING STAR PLOT
    # =====================================================

    for kode_produk, group in (
        plot_df.groupby(
            'kode_produk'
        )
    ):

        nama_produk = (
            group['nama_produk']
            .iloc[0]
        )

        line_color = (
            color_mapping.get(
                kode_produk,
                default_color
            )
        )

        rank = (
            rank_mapping.get(
                kode_produk,
                '?'
            )
        )

        label_with_rank = (
            f"Rank {rank}: "
            f"{nama_produk}"
        )

        ax.plot(
            group['tgl_transaksi'],
            group['Normalized'],
            marker='o',
            markersize=4,
            linewidth=2.5,
            color=line_color,
            label=label_with_rank
        )

    # =====================================================
    # TITLE
    # =====================================================

    font_title = {
        'family': 'sans-serif',
        'color': 'black',
        'weight': 'bold',
        'size': 16
    }

    font_label = {
        'family': 'sans-serif',
        'weight': 'normal',
        'size': 12
    }

    ax.set_title(
        'ANALISIS PERTUMBUHAN RELATIF '
        'PRODUK RISING STAR\n'
        '(Dengan Benchmark Top 3 '
        'Total Penjualan)',
        fontdict=font_title,
        pad=20
    )

    ax.set_xlabel(
        'Periode Tanggal',
        fontdict=font_label,
        labelpad=10
    )

    ax.set_ylabel(
        'Indeks Pertumbuhan '
        '(Base 100)',
        fontdict=font_label,
        labelpad=10
    )

    # =====================================================
    # GRID & BASELINE
    # =====================================================

    ax.grid(
        True,
        linestyle='--',
        linewidth=0.5,
        alpha=0.5
    )

    ax.axhline(
        y=100,
        color='black',
        linestyle='-',
        linewidth=1,
        alpha=0.5
    )

    # =====================================================
    # FORMAT AXIS
    # =====================================================

    plt.xticks(
        rotation=45,
        ha='right',
        fontsize=10
    )

    plt.yticks(fontsize=10)

    # =====================================================
    # SORT LEGEND
    # =====================================================

    handles, labels = (
        ax.get_legend_handles_labels()
    )

    top_sales_items = []
    rising_items = []

    for h, l in zip(handles, labels):

        if l.startswith('Top Sales'):
            top_sales_items.append((h, l))
        else:
            rising_items.append((h, l))

    rising_items = sorted(
        rising_items,
        key=lambda x: int(
            x[1]
            .split(':')[0]
            .split()[1]
        )
    )

    final_legend = (
        top_sales_items
        + rising_items
    )

    final_handles = [
        x[0]
        for x in final_legend
    ]

    final_labels = [
        x[1]
        for x in final_legend
    ]

    # =====================================================
    # LEGEND
    # =====================================================

    ax.legend(
        final_handles,
        final_labels,
        title="Kategori Produk",
        title_fontsize=12,
        fontsize=10,
        bbox_to_anchor=(1.02, 1),
        loc='upper left',
        borderaxespad=0,
        frameon=True,
        shadow=True
    )

    # =====================================================
    # SAVE
    # =====================================================

    plt.tight_layout()

    plt.savefig(
        'rising_star_index.png',
        bbox_inches='tight'
    )

    plt.close()

# =========================================================
# VISUALISASI ACTUAL SALES
# =========================================================

if len(plot_df) > 0:

    fig2 = plt.figure(
        figsize=(15, 8),
        dpi=100
    )

    ax2 = fig2.add_subplot(111)

    # =====================================================
    # CHART ACTUAL PAKAI color_mapping & rank_mapping
    # YANG SAMA DENGAN CHART INDEX (SESUAI SNIPPET RESMI)
    # =====================================================

    # =====================================================
    # TOP 3 SALES
    # =====================================================

    for idx, (
        kode_produk,
        group
    ) in enumerate(
        top3_plot_df.groupby(
            'kode_produk'
        )
    ):

        nama_produk = (
            group['nama_produk']
            .iloc[0]
        )

        grey_color = (
            grey_colors[idx]
            if idx < len(grey_colors)
            else '#808080'
        )

        ax2.plot(
            group['tgl_transaksi'],
            group['total_nilai'],
            linestyle='--',
            linewidth=2,
            marker='o',
            markersize=3,
            color=grey_color,
            alpha=0.7,
            label=f"Top Sales: {nama_produk}"
        )

    # =====================================================
    # RISING STAR ACTUAL - SEMUA PRODUK
    # =====================================================

    for kode_produk, group in (
        plot_df.groupby(
            'kode_produk'
        )
    ):

        nama_produk = (
            group['nama_produk']
            .iloc[0]
        )

        line_color = (
            color_mapping.get(
                kode_produk,
                default_color
            )
        )

        rank = (
            rank_mapping.get(
                kode_produk,
                '?'
            )
        )

        label_with_rank = (
            f"Rank {rank}: "
            f"{nama_produk}"
        )

        ax2.plot(
            group['tgl_transaksi'],
            group['total_nilai'],
            marker='o',
            markersize=4,
            linewidth=2.5,
            color=line_color,
            label=label_with_rank
        )

    # =====================================================
    # TITLE
    # =====================================================

    ax2.set_title(
        'ANALISIS NILAI PENJUALAN '
        'PRODUK RISING STAR\n'
        '(Nilai Penjualan Asli)',
        fontdict=font_title,
        pad=20
    )

    ax2.set_xlabel(
        'Periode Tanggal',
        fontdict=font_label,
        labelpad=10
    )

    ax2.set_ylabel(
        'Total Nilai Penjualan',
        fontdict=font_label,
        labelpad=10
    )

    # =====================================================
    # GRID
    # =====================================================

    ax2.grid(
        True,
        linestyle='--',
        linewidth=0.5,
        alpha=0.5
    )

    # =====================================================
    # FORMAT AXIS
    # =====================================================

    plt.xticks(
        rotation=45,
        ha='right',
        fontsize=10
    )

    plt.yticks(fontsize=10)

    # =====================================================
    # SORT LEGEND
    # =====================================================

    handles2, labels2 = (
        ax2.get_legend_handles_labels()
    )

    top_sales_items2 = []
    rising_items2 = []

    for h, l in zip(
        handles2,
        labels2
    ):

        if l.startswith('Top Sales'):
            top_sales_items2.append((h, l))
        else:
            rising_items2.append((h, l))

    rising_items2 = sorted(
        rising_items2,
        key=lambda x: int(
            x[1]
            .split(':')[0]
            .split()[1]
        )
    )

    final_legend2 = (
        top_sales_items2
        + rising_items2
    )

    final_handles2 = [
        x[0]
        for x in final_legend2
    ]

    final_labels2 = [
        x[1]
        for x in final_legend2
    ]

    # =====================================================
    # LEGEND
    # =====================================================

    ax2.legend(
        final_handles2,
        final_labels2,
        title="Kategori Produk",
        title_fontsize=12,
        fontsize=10,
        bbox_to_anchor=(1.02, 1),
        loc='upper left',
        borderaxespad=0,
        frameon=True,
        shadow=True
    )

    # =====================================================
    # SAVE
    # =====================================================

    plt.tight_layout()

    plt.savefig(
        'rising_star_actual.png',
        bbox_inches='tight'
    )

    plt.close()

# =========================================================
# PREPARE BASKET DATA
# =========================================================

basket = (
    df.groupby(
        ['nomor_struk', 'nama_produk']
    )['jumlah_terjual']
    .sum()
    .unstack()
    .fillna(0)
)

basket = (
    basket > 0
).astype(int)

# =========================================================
# APRIORI
# =========================================================

frequent_items = apriori(
    basket,
    min_support=0.01,
    use_colnames=True
)

# =========================================================
# ASSOCIATION RULES
# =========================================================

rules = association_rules(
    frequent_items,
    metric='lift',
    min_threshold=1
)

# =========================================================
# FILTER RULES
# =========================================================

rules = rules[
    rules['lift'] >= 2
]

rising_products = (
    summary['Nama Produk']
    .tolist()
)

def contains_rising_star(row):

    antecedent_check = any(
        item in rising_products
        for item in row['antecedents']
    )

    consequent_check = any(
        item in rising_products
        for item in row['consequents']
    )

    return (
        antecedent_check
        or consequent_check
    )

rules = rules[
    rules.apply(
        contains_rising_star,
        axis=1
    )
]

# =========================================================
# URUTAN PRODUK BERDASARKAN SUPPORT INDIVIDUAL
# =========================================================

item_support = (
    frequent_items[
        frequent_items['itemsets'].apply(len) == 1
    ].copy()
)

item_support['product'] = item_support['itemsets'].apply(
    lambda x: list(x)[0]
)

item_support_dict = dict(
    zip(item_support['product'], item_support['support'])
)

def sort_by_support(itemset):
    return ', '.join(
        sorted(
            list(itemset),
            reverse=True
        )
    )

# =========================================================
# FORMAT RULES
# =========================================================

rules['Jika Membeli'] = (
    rules['antecedents']
    .apply(sort_by_support)
)

rules['Maka Membeli'] = (
    rules['consequents']
    .apply(sort_by_support)
)

total_invoice = (
    df['nomor_struk']
    .nunique()
)

rules['Jumlah Invoice'] = (
    rules['support']
    * total_invoice
).astype(int)

rules['Support'] = rules['support'].apply(fmt)
rules['Confidence'] = rules['confidence'].apply(fmt)
rules['Lift'] = rules['lift'].apply(fmt)

rules_output = rules[[
    'Jika Membeli',
    'Maka Membeli',
    'Jumlah Invoice',
    'Support',
    'Confidence',
    'Lift'
]]

# =========================================================
# SORTING
# =========================================================

rules_output = (
    rules_output.sort_values(
        by=[
            'Lift',
            'Support',
            'Confidence'
        ],
        ascending=False
    )
)

# =========================================================
# FORMAT DATA TYPE
# =========================================================

summary['Total Penjualan'] = pd.to_numeric(
    summary['Total Penjualan'],
    errors='coerce'
)

rules_output['Jumlah Invoice'] = pd.to_numeric(
    rules_output['Jumlah Invoice'],
    errors='coerce'
)

# =========================================================
# EXPORT EXCEL
# =========================================================

with pd.ExcelWriter(
    'retail_insight.xlsx',
    engine='openpyxl'
) as writer:

    # =====================================================
    # EXPORT SHEET
    # =====================================================

    summary.to_excel(
        writer,
        sheet_name='Rising Star',
        index=False
    )

    rules_output.to_excel(
        writer,
        sheet_name='Potential Packaging',
        index=False
    )

    # =====================================================
    # ACCESS WORKBOOK
    # =====================================================

    workbook = writer.book

    ws1 = writer.sheets['Rising Star']
    ws2 = writer.sheets['Potential Packaging']

    # =====================================================
    # AUTO WIDTH - RISING STAR
    # =====================================================

    for column_cells in ws1.columns:

        length = max(
            len(str(cell.value))
            if cell.value is not None
            else 0
            for cell in column_cells
        )

        ws1.column_dimensions[
            column_cells[0].column_letter
        ].width = length + 5

    # =====================================================
    # AUTO WIDTH - PACKAGING
    # =====================================================

    for column_cells in ws2.columns:

        length = max(
            len(str(cell.value))
            if cell.value is not None
            else 0
            for cell in column_cells
        )

        ws2.column_dimensions[
            column_cells[0].column_letter
        ].width = length + 5

    # =====================================================
    # FORMAT ANGKA - RISING STAR
    # =====================================================

    # Growth % - format sudah dihandle di Python
    # Total Penjualan
    for cell in ws1['D'][1:]:

        cell.number_format = '#,##0'

    # =====================================================
    # FORMAT ANGKA - POTENTIAL PACKAGING
    # =====================================================

    # Jumlah Invoice
    for cell in ws2['C'][1:]:

        cell.number_format = '#,##0'

print('====================================')
print('PROCESS SUCCESS')
print('====================================')
print('File generated:')
print('- retail_insight.xlsx')
print('- rising_star_index.png')
print('- rising_star_actual.png')
print('====================================')
