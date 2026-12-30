"""轻量 XLSX 写入器：数值使用真正的数字单元格，数据区域导出为 Excel Table。"""
from __future__ import annotations

import re
from itertools import chain
from math import isfinite
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

_MAIN = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
_REL = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
_PACKAGE = 'http://schemas.openxmlformats.org/package/2006/relationships'
_MIME = 'application/vnd.openxmlformats-officedocument.spreadsheetml'
_TABLE_MIME = 'application/vnd.openxmlformats-officedocument.spreadsheetml.table+xml'
_STYLES = f'''<styleSheet xmlns="{_MAIN}">
<numFmts count="1"><numFmt numFmtId="164" formatCode="#,##0.000000"/></numFmts>
<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>
<font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font></fonts>
<fills count="4"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FF143447"/></patternFill></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FF08685E"/></patternFill></fill></fills>
<borders count="1"><border/></borders>
<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/>
</cellStyleXfs>
<cellXfs count="5">
<xf xfId="0"/><xf xfId="0" fontId="1" fillId="2" applyFont="1" applyFill="1"/>
<xf xfId="0" fontId="1" fillId="3" applyFont="1" applyFill="1"/>
<xf xfId="0" numFmtId="10" applyNumberFormat="1"/>
<xf xfId="0" numFmtId="164" applyNumberFormat="1"/>
</cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>'''


def _col(i):
    label = ''
    while i:
        i, rem = divmod(i - 1, 26)
        label = chr(65 + rem) + label
    return label


def _cell(address, value, style):
    if value is None:
        return ''
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not isfinite(value):
            raise ValueError(f'{address}: 非有限数值')
        # 显式 t="n"，让不完整的 Office 兼容实现也识别为数值。
        return f'<c r="{address}" s="{style}" t="n"><v>{value}</v></c>'
    text = escape(re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', str(value)))
    return f'<c r="{address}" s="{style}" t="inlineStr"><is><t>{text}</t></is></c>'


# 仅控制显示宽度；列的存在与排列由报表行字典决定，新增字段默认宽 16。
_WIDTHS = {
    'TP': 9, 'SP': 9, 'PP': 9, 'DP': 9, 'CP': 9, 'EP': 9, '排名': 11, '批量': 12, 'CP 模式': 13,
    '调用次数': 14, 'KV 长度': 14, 'PP Stage': 14, '框架': 14, '明细行号': 14,
    '阶段': 15, '本地序长': 15, '总请求数': 15, '最大句长': 15, '输入长度': 15, '输出长度': 15,
    '计算 ms': 17, '访存 ms': 17, '通信 ms': 17, '总耗时 ms': 17, '瓶颈': 17,
    '总并发上限': 17, '有效总并发': 17, '峰值 TFLOPS': 18, '平均 TFLOPS': 18,
    '算子耗时 ms': 18, '单次耗时 ms': 18, '去重耗时 ms': 18, 'Stage 内占比 %': 18,
    '计算利用率 %': 18, '访存利用率 %': 18, '互联利用率 %': 18,
    '专家权重读取字节': 22, 'HBM 字节': 20, '通信字节': 20, '去重通信字节': 20, '平均访存 GB/s': 20,
    'HBM 峰值 GB/s': 20, '互联峰值 GB/s': 20, 'FLOPs': 21, '算术强度 FLOP/B': 21,
    '执行路径': 22, '硬件': 23, 'Kernel': 24, '算子类型': 28, '层': 30, '模型': 34,
    '输入张量': 55, '输入 Shape': 53, '输入 dtype': 35, '输出张量': 47, '输出 Shape': 42,
    '输出 dtype': 28, '备注': 46, '算子名': 48, '最慢实例': 52, '排查建议': 62, '说明': 48,
}


def _table_name(name, index):
    names = {'算子明细': 'OperatorDetails', '热点分析': 'HotspotAnalysis', '统计汇总': 'ProfileSummary'}
    return names.get(name, f'ProfileTable{index}')


def _sheet(stream, rows, footer, *, table_id=None, table_name=None):
    rows = iter(rows)
    first = next(rows, None)
    titles = list(first) if first else ['阶段', '说明']
    widths = _WIDTHS
    if '算子名' in titles:
        widths = {**widths, '算子类型': 25, 'Kernel': 25, '计费精度': 15, 'HBM 字节': 19, '通信字节': 19}

    def write(xml):
        stream.write(xml.encode('utf-8'))

    def row(i, values, styles):
        data = ''.join(_cell(f'{_col(j)}{i}', val, style)
                       for j, (val, style) in enumerate(zip(values, styles, strict=True), 1))
        write(f'<row r="{i}" ht="20" customHeight="1">{data}</row>')

    write(f'<worksheet xmlns="{_MAIN}" xmlns:r="{_REL}"><sheetViews><sheetView workbookViewId="0">'
          '<pane xSplit="3" ySplit="1" topLeftCell="D2" activePane="bottomRight" state="frozen"/>'
          '</sheetView></sheetViews><cols>')
    for j, title in enumerate(titles, 1):
        width = widths.get(title, 16)
        write(f'<col min="{j}" max="{j}" width="{width}" customWidth="1"/>')
    write('</cols><sheetData>')
    row(1, titles, [1] * len(titles))
    styles = [3 if t.endswith('%') else 4 if t.endswith(('ms', 'TFLOPS', 'GB/s', 'FLOP/B')) else 0
              for t in titles]
    end = 1
    if first is not None:
        for end, record in enumerate(chain((first,), rows), 2):
            if record.keys() != first.keys():
                raise ValueError(f'第 {end} 行字段与表头不一致：{record.keys() ^ first.keys()}')
            row(end, (record[title] for title in titles), styles)
    for i, (heading, values) in enumerate(footer, end + 2):
        row(i, values, [2 if heading else 4 if isinstance(v, float) else 0 for v in values])
    write('</sheetData>')
    if end > 1:
        ref = f'A1:{_col(len(titles))}{end}'
        write(f'<autoFilter ref="{ref}"/>')
        if table_id is not None:
            write('<tableParts count="1"><tablePart r:id="rId1"/></tableParts>')
    write('</worksheet>')
    return (table_id, table_name, ref, titles) if table_id is not None and end > 1 else None


def _rels(items):
    links = ''.join(f'<Relationship Id="rId{i}" Type="{_REL}/{kind}" Target="{target}"/>'
                    for i, (kind, target) in enumerate(items, 1))
    return f'<Relationships xmlns="{_PACKAGE}">{links}</Relationships>'


def _table_xml(table_id, name, ref, titles):
    columns = ''.join(f'<tableColumn id="{i}" name="{escape(str(title))}"/>'
                      for i, title in enumerate(titles, 1))
    return (f'<table xmlns="{_MAIN}" id="{table_id}" name="{name}" displayName="{name}" '
            f'ref="{ref}" totalsRowShown="0">'
            f'<autoFilter ref="{ref}"/><tableColumns count="{len(titles)}">{columns}</tableColumns>'
            '<tableStyleInfo name="TableStyleMedium2" showFirstColumn="0" showLastColumn="0" '
            'showRowStripes="1" showColumnStripes="0"/></table>')


def write_workbook(path, sheets):
    with ZipFile(path, 'w', compression=ZIP_DEFLATED) as z:
        refs, overrides = [], []
        links = []
        tables = []
        for i, (name, rows, footer) in enumerate(sheets, 1):
            target = f'worksheets/sheet{i}.xml'
            refs.append(f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>')
            overrides.append(f'<Override PartName="/xl/{target}" ContentType="{_MIME}.worksheet+xml"/>')
            links.append(('worksheet', target))
            table_meta = None
            table_id = i
            table_name = _table_name(name, i)
            with z.open('xl/' + target, 'w') as stream:
                table_meta = _sheet(stream, rows, footer, table_id=table_id, table_name=table_name)
            if table_meta:
                _, table_name, ref, titles = table_meta
                table_target = f'tables/table{i}.xml'
                tables.append((i, table_name, ref, titles, table_target))
                overrides.append(f'<Override PartName="/xl/{table_target}" ContentType="{_TABLE_MIME}"/>')
                z.writestr(f'xl/worksheets/_rels/sheet{i}.xml.rels',
                           _rels([('table', f'../{table_target}')]))
                z.writestr(f'xl/{table_target}', _table_xml(i, table_name, ref, titles))
        z.writestr('[Content_Types].xml',
                   '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="xml" ContentType="application/xml"/>'
                   f'<Override PartName="/xl/workbook.xml" ContentType="{_MIME}.sheet.main+xml"/>'
                   f'<Override PartName="/xl/styles.xml" ContentType="{_MIME}.styles+xml"/>'
                   + ''.join(overrides) + '</Types>')
        z.writestr('_rels/.rels', _rels([('officeDocument', 'xl/workbook.xml')]))
        z.writestr('xl/workbook.xml', f'<workbook xmlns="{_MAIN}" xmlns:r="{_REL}">'
                   '<bookViews><workbookView/></bookViews><sheets>' + ''.join(refs) +
                   '</sheets><calcPr calcMode="auto" fullCalcOnLoad="1" forceFullCalc="1"/></workbook>')
        z.writestr('xl/_rels/workbook.xml.rels', _rels(links + [('styles', 'styles.xml')]))
        z.writestr('xl/styles.xml', _STYLES)
