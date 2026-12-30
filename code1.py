def get_chunk(cls, text:str, max_token_len:int=600,cover_content:int=150):
    chunk_text =[]
    curr_len= 0
    curr_chunk=''

    lines =text.split('\n')
    for line in lines:
        line = line.replace(' ','')
        line_len = len(enc.encode(line))
        if line_len > max_token_len:
            print('warning line_len=',line_len)
        if curr_len + line_len <= max_token_len:
            curr_chunk+=line+'\n'
            curr_len += line_len +1
        else:
            chunk_text.append(cur_chunk)
            curr_chunk = cur_chunk[-cover_content:] + line
            curr_len = line_len +cover_content

    if curr_chunk:
        chunk_text.append(curr_chunk)
    return chunk_text 