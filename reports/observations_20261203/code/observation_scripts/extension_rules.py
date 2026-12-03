"""Conservative lexical spans, restricted application AST, raw retrieval parser."""
import re
IDENT=r"(?:[^\W\d]|_)[\w'✝]*(?:\.(?:[^\W\d]|\d)[\w'✝]*)*"
LEX=re.compile(r'"(?:\\.|[^"\\])*"|'+IDENT+r'|\d+|[^\s]',re.U)
WORDS=set('exact apply rw simp only intro constructor have let by fun forall match with at using show from calc rintro rcases cases obtain rename_i all_goals first repeat try aesop omega linarith nlinarith norm_num ring ring_nf rfl decide'.split())
def state_part(text):
    if 'Here is the current STATE:\n' in text:
        return text.split('Here is the current STATE:\n',1)[1].split('**Please generate a TACTIC',1)[0].strip()
    if '\nSTATE:\n' in text:return text.split('\nSTATE:\n',1)[1].split('\nTACTIC:',1)[0].strip()
    raise ValueError('BLOCKED_FIELD_STATE')
def locals_in(state):
    names={};bad=set()
    for line in state.splitlines():
        m=re.fullmatch(r'\s*('+IDENT+r')\s*:\s*(.+)',line)
        if not m:continue
        name,typ=m.groups()
        if '✝' in name or name in names and names[name]!=typ:bad.add(name)
        names[name]=typ
    return {k:v for k,v in names.items() if k not in bad}
def entries(text):
    marker="And here're some theorems that may be helpful:"
    start=text.find(marker)
    if start<0:raise ValueError('BLOCKED_FIELD_RETRIEVAL')
    start+=len(marker);end=text.find('\nSTATE:\n',start)
    if end<0:end=len(text)
    section=text[start:end]
    hits=list(re.finditer(r'(?m)^\s*ID:\s*(\d+)\s*\n',section))
    result=[]
    for i,h in enumerate(hits):
        a=start+h.start();b=start+(hits[i+1].start() if i+1<len(hits) else len(section));raw=text[a:b]
        name=re.search(r'(?m)^\s*Formal name:\s*([^\n]+)',raw)
        statement=re.search(r'(?m)^\s*Formal statement:\s*(\S.*)',raw)
        if not name or not statement:raise ValueError('BLOCKED_ENTRY_SCHEMA')
        result.append(dict(start=a,end=b,name=name.group(1).strip(),id=int(h.group(1)),raw=raw))
    if len(result)!=6 or len({e['id'] for e in result})!=6:raise ValueError('BLOCKED_ENTRY_COUNT')
    return result
def spans(text,local_names,global_names):
    unsafe=bool(re.search(r'\b(have|let|fun|intro|rintro|obtain|rcases|cases|rename_i)\b',text))
    result=[]
    if '/-' in text or '--' in text:return [dict(start=0,end=len(text),text=text,category='UNSUPPORTED_COMMENT')]
    for m in LEX.finditer(text):
        word=m.group();root=word.split('.')[0]
        if word in WORDS:cat='keyword'
        elif word in global_names and root in local_names:cat='ambiguous_identifier'
        elif word in global_names:cat='retrieved_global_name'
        elif root in local_names and not unsafe:cat='local_reference'
        elif re.fullmatch(IDENT,word):cat='unknown_identifier'
        elif word[0]=='"' or word.isnumeric():cat='literal'
        else:cat='syntax'
        result.append(dict(start=m.start(),end=m.end(),text=word,category=cat))
    return result
def term_ast(tactic):
    match=re.fullmatch(r'(exact|apply)\s+(.+)',tactic.strip(),re.S)
    if not match:raise ValueError('UNSUPPORTED_TACTIC_FAMILY')
    expr=match.group(2);tokens=[m.group() for m in LEX.finditer(expr)]
    if not tokens or any(t not in {'(',')'} and not re.fullmatch(IDENT,t) and not t.isnumeric() for t in tokens):raise ValueError('UNSUPPORTED_TERM_SYNTAX')
    if any(t in WORDS for t in tokens):raise ValueError('UNSUPPORTED_BINDER_OR_TACTIC')
    pos=0
    def atom():
        nonlocal pos
        if pos>=len(tokens) or tokens[pos]==')':raise ValueError('EXPECTED_ATOM')
        token=tokens[pos];pos+=1
        if token=='(':
            tree=application()
            if pos>=len(tokens) or tokens[pos]!=')':raise ValueError('UNBALANCED_PARENS')
            pos+=1;return tree
        return ('atom',token)
    def application():
        tree=atom()
        while pos<len(tokens) and tokens[pos]!=')':tree=('app',tree,atom())
        return tree
    tree=application()
    if pos!=len(tokens):raise ValueError('TRAILING_TOKENS')
    def counts(t):
        if t[0]=='atom':return (1,1,1)
        a,b=counts(t[1]),counts(t[2]);return (1+max(a[0],b[0]),1+a[1]+b[1],a[2]+b[2])
    depth,nodes,leaves=counts(tree)
    return dict(depth=depth,nodes=nodes,leaves=leaves,ast=tree)
def self_test():
    assert term_ast('exact h')['depth']==1
    assert term_ast('exact f h')['nodes']==3
    assert term_ast('exact f (g h)')['depth']==3
    a=term_ast('exact f (f a b) (f c d)');b=term_ast('exact f (f (f a b) c) d')
    assert a['nodes']==b['nodes'] and a['leaves']==b['leaves'] and a['depth']!=b['depth']
    for x in ['exact (h','exact h)','exact fun x => x','exact h + g','rw [h]']:
        try:term_ast(x)
        except ValueError:pass
        else:raise AssertionError(x)
    assert spans('exact h1',{'h1':'P'},set())[-1]['category']=='local_reference'
    assert spans('intro h1',{'h1':'P'},set())[-1]['category']=='unknown_identifier'
